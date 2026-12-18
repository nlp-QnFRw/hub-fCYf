/* Mini Harness 前端：只读服务端事件日志，并按事件渲染每一步。 */
(function () {
  'use strict';

  const STORAGE_KEY = 'mini_harness_session_id';
  const $ = (id) => document.getElementById(id);

  const chatEl = $('chat');
  const messagesEl = $('messages');
  const emptyState = $('emptyState');
  const inputEl = $('input');
  const sendBtn = $('sendBtn');
  const composer = $('composer');
  const bannerEl = $('banner');
  const toastEl = $('toast');
  const statusDot = $('statusDot');
  const statusText = $('statusText');
  const modeBadge = $('modeBadge');
  const modelName = $('modelName');
  const searchName = $('searchName');
  const toolName = $('toolName');
  const keySourceName = $('keySourceName');
  const searchKeyName = $('searchKeyName');

  const state = {
    sessionId: localStorage.getItem(STORAGE_KEY) || '',
    events: [],
    seq: 0,
    running: false,
    activeRunId: null,
    lastError: null,
    polling: false,
    pollTimer: null,
    health: null,
    mode: '',
    model: '',
    tools: [],
    webSearchEnabled: false,
    keySource: '',
    searchBackend: '',
    searchKeySource: '',
  };

  let toastTimer = null;

  // ---------------- 基础工具 ----------------
  function escapeHtml(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (ch) => {
      switch (ch) {
        case '&': return '&amp;';
        case '<': return '&lt;';
        case '>': return '&gt;';
        case '"': return '&quot;';
        case "'": return '&#39;';
        default: return ch;
      }
    });
  }

  function escapeAttr(value) {
    return escapeHtml(value).replace(/`/g, '&#96;');
  }

  function safeUrl(value) {
    const url = String(value || '').trim();
    return /^https?:\/\//i.test(url) ? url : '#';
  }

  function formatTime(value) {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return '';
    return date.toLocaleTimeString('zh-CN', { hour12: false });
  }

  function formatDuration(ms) {
    const value = Number(ms || 0);
    if (value < 1000) return `${value} ms`;
    return `${(value / 1000).toFixed(1)} s`;
  }

  function showToast(message) {
    toastEl.textContent = message;
    toastEl.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toastEl.hidden = true; }, 4200);
  }

  function showBanner(message, kind) {
    bannerEl.hidden = false;
    bannerEl.className = 'banner' + (kind ? ' ' + kind : '');
    bannerEl.textContent = message;
  }

  function hideBanner() {
    bannerEl.hidden = true;
  }

  async function api(path, options) {
    const opts = options || {};
    const headers = Object.assign({ 'Content-Type': 'application/json' }, opts.headers || {});
    let response;
    try {
      response = await fetch(path, Object.assign({}, opts, { headers }));
    } catch (err) {
      const networkError = new Error('无法连接后端服务：' + err.message);
      networkError.network = true;
      throw networkError;
    }
    let data = null;
    try { data = await response.json(); } catch (_) { /* 非 JSON 错误 */ }
    if (!response.ok) {
      const error = new Error((data && data.error) || `HTTP ${response.status}`);
      error.status = response.status;
      throw error;
    }
    return data;
  }

  // ---------------- Markdown（安全优先：先转义，再做有限语法） ----------------
  function renderInline(text) {
    const stash = [];
    const keep = (html) => {
      stash.push(html);
      return `\u0002STASH${stash.length - 1}\u0002`;
    };

    let s = String(text || '');
    // 行内代码先保护，避免里面的 URL / 星号被继续处理。
    s = s.replace(/`([^`\n]+)`/g, (_, code) => keep(`<code>${code}</code>`));

    // Markdown 链接：[label](https://...)
    s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) =>
      keep(`<a href="${escapeAttr(url)}" target="_blank" rel="noopener noreferrer">${label}</a>`)
    );

    // 裸 URL 自动链接。
    s = s.replace(/(https?:\/\/[^\s<>()]+)/g, (url) =>
      keep(`<a href="${escapeAttr(url)}" target="_blank" rel="noopener noreferrer">${url}</a>`)
    );

    s = s.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/\u0002STASH(\d+)\u0002/g, (_, index) => stash[Number(index)] || '');
    return s;
  }

  function renderMarkdown(text) {
    if (!text) return '';
    let source = escapeHtml(text);
    const blocks = [];

    source = source.replace(/```[a-zA-Z0-9_-]*\n?([\s\S]*?)```/g, (_, code) => {
      blocks.push(`<pre class="md-code"><code>${code.replace(/\n$/, '')}</code></pre>`);
      return `\u0000BLOCK${blocks.length - 1}\u0000`;
    });

    const parts = source.split(/\n{2,}/).map((part) => {
      const trimmed = part.trim();
      if (!trimmed) return '';
      if (/^\u0000BLOCK\d+\u0000$/.test(trimmed)) return trimmed;

      const lines = trimmed.split('\n');
      const heading = trimmed.match(/^(#{1,3})\s+(.+)$/);
      if (heading && lines.length === 1) {
        const level = heading[1].length;
        return `<h${level}>${renderInline(heading[2])}</h${level}>`;
      }

      if (lines.every((line) => /^>\s?/.test(line.trim()))) {
        const body = lines.map((line) => renderInline(line.trim().replace(/^>\s?/, ''))).join('<br>');
        return `<blockquote>${body}</blockquote>`;
      }

      if (lines.every((line) => /^[-*]\s+/.test(line.trim()))) {
        const items = lines.map((line) => `<li>${renderInline(line.trim().replace(/^[-*]\s+/, ''))}</li>`).join('');
        return `<ul>${items}</ul>`;
      }

      if (lines.every((line) => /^\d+\.\s+/.test(line.trim()))) {
        const items = lines.map((line) => `<li>${renderInline(line.trim().replace(/^\d+\.\s+/, ''))}</li>`).join('');
        return `<ol>${items}</ol>`;
      }

      return `<p>${lines.map(renderInline).join('<br>')}</p>`;
    });

    let html = parts.join('\n');
    html = html.replace(/\u0000BLOCK(\d+)\u0000/g, (_, index) => blocks[Number(index)] || '');
    return html;
  }

  // ---------------- 事件步骤渲染 ----------------
  function stepFrame(kind, icon, title, meta, body) {
    return (
      `<div class="step ${kind}">` +
        `<div class="step-head">` +
          `<span class="step-icon">${icon}</span>` +
          `<span class="step-title">${escapeHtml(title)}</span>` +
          `<span class="step-meta">${escapeHtml(meta || '')}</span>` +
        `</div>` +
        `<div class="step-body">${body}</div>` +
      `</div>`
    );
  }

  function renderSource(source) {
    const isKnowledge = Boolean(source && source.kind === 'knowledge');
    const url = source && source.url ? String(source.url) : '';
    const title = source && source.title ? String(source.title) : url;
    const summary = source ? (source.summary || source.snippet || '') : '';
    const meta = [source && source.site_name, source && source.date, source && source.meta]
      .filter(Boolean)
      .map(escapeHtml)
      .join(' · ');
    const shownPath = isKnowledge ? (source.path || url) : url;
    const inner =
      `<div class="source-title">${escapeHtml(title)}</div>` +
      `<div class="source-url">${escapeHtml(shownPath)}</div>` +
      (summary ? `<div class="source-snippet">${escapeHtml(summary)}</div>` : '') +
      (meta ? `<div class="source-meta">${meta}</div>` : '');
    if (isKnowledge) {
      return `<div class="source knowledge-source">${inner}</div>`;
    }
    return (
      `<a class="source" href="${escapeAttr(safeUrl(url))}" target="_blank" rel="noopener noreferrer">` +
        inner +
      `</a>`
    );
  }

  function renderStep(event) {
    const d = event.data || {};
    const round = d.round ? `第 ${d.round} 轮` : '';

    if (event.type === 'llm.request') {
      const tools = (d.tools || []).map((tool) => `<span class="chip">${escapeHtml(tool)}</span>`).join('');
      const search = d.web_search ? '<span class="chip good">内置联网搜索</span>' : '';
      const model = d.model ? `，模型 <code>${escapeHtml(d.model)}</code>` : '';
      return stepFrame(
        'llm-request',
        '↗',
        '请求模型',
        round,
        `<p>携带 <strong>${escapeHtml(d.message_count)}</strong> 条消息${model}。</p>` +
          (tools || search
            ? `<div class="chips">${tools}${search}</div>`
            : '<p class="step-note">未注册本地工具</p>')
      );
    }

    if (event.type === 'web_search.result') {
      const sources = Array.isArray(d.sources) ? d.sources : [];
      const count = Number(d.count || 0);
      let body = '<p>火山方舟内置联网搜索已启用。';
      if (d.used) {
        body += count > 0
          ? `本次触发 <strong>${escapeHtml(count)}</strong> 次搜索，返回 <strong>${escapeHtml(sources.length)}</strong> 个引用来源。`
          : `返回 <strong>${escapeHtml(sources.length)}</strong> 个引用来源。`;
      } else {
        body += '模型判断本次不需要联网，未触发搜索。';
      }
      body += '</p>';
      if (sources.length > 0) {
        body += `<div class="sources">${sources.map(renderSource).join('')}</div>`;
      }
      return stepFrame('web-search', '⌕', '联网搜索 · 方舟内置', round, body);
    }

    if (event.type === 'llm.response') {
      const calls = Array.isArray(d.tool_calls) ? d.tool_calls : [];
      let body = '';
      if (calls.length > 0) {
        body += `<p>模型决定调用 <strong>${calls.length}</strong> 个工具：</p>`;
        calls.forEach((call) => {
          const args = JSON.stringify(call.arguments || {}, null, 2);
          const parseError = call.parse_error
            ? ` <span class="chip bad">参数解析失败</span>`
            : '';
          body +=
            `<p><code>${escapeHtml(call.name || '?')}</code>${parseError}</p>` +
            `<pre>${escapeHtml(args)}</pre>`;
        });
      } else {
        body += '<p>模型返回最终文本（见下方最终回答）。</p>';
      }
      if (d.content) {
        const content = String(d.content);
        const preview = content.length > 600 ? content.slice(0, 600) + '…' : content;
        body += `<div class="step-text">${escapeHtml(preview)}</div>`;
      }
      if (d.finish_reason) {
        body += `<div class="step-note">finish_reason: ${escapeHtml(d.finish_reason)}</div>`;
      }
      return stepFrame('llm-response', '◆', '模型响应', round, body);
    }

    if (event.type === 'tool.call') {
      const raw = d.arguments && Object.keys(d.arguments).length
        ? JSON.stringify(d.arguments, null, 2)
        : (typeof d.arguments_raw === 'string' ? d.arguments_raw : '{}');
      const error = d.parse_error ? `<span class="chip bad">参数解析失败</span>` : '';
      return stepFrame(
        'tool-call',
        '⚙',
        `调用工具 · ${d.name || '?'}`,
        round,
        `<p>Harness 执行工具 <code>${escapeHtml(d.name || '?')}</code> ${error}</p>` +
          `<pre>${escapeHtml(raw)}</pre>`
      );
    }

    if (event.type === 'tool.result') {
      const metadata = d.metadata || {};
      const sources = Array.isArray(metadata.sources) ? metadata.sources : [];
      const content = String(d.content || '');
      const status = d.ok
        ? '<span class="chip good">成功</span>'
        : '<span class="chip bad">失败</span>';
      let body = `<p>工具 <code>${escapeHtml(d.name || '?')}</code> 返回 ${status}</p>`;

      if (sources.length > 0) {
        body += `<div class="sources">${sources.map(renderSource).join('')}</div>`;
        body +=
          `<details class="raw"><summary>查看工具原始输出</summary>` +
            `<pre>${escapeHtml(content)}</pre>` +
          `</details>`;
      } else {
        const preview = content.length > 1800 ? content.slice(0, 1800) + '…' : content;
        body += `<div class="step-text">${escapeHtml(preview)}</div>`;
        if (content.length > 1800) {
          body +=
            `<details class="raw"><summary>查看完整工具输出</summary>` +
              `<pre>${escapeHtml(content)}</pre>` +
            `</details>`;
        }
      }
      return stepFrame(
        d.ok ? 'tool-result' : 'tool-result failed',
        '↩',
        `工具结果 · ${d.name || '?'}`,
        round,
        body
      );
    }

    return stepFrame('llm-response', '·', event.type || '事件', '', '<div class="step-note">未识别的事件类型</div>');
  }

  function renderRun(run) {
    const steps = run.events.filter((event) =>
      ['llm.request', 'web_search.result', 'llm.response', 'tool.call', 'tool.result'].includes(event.type)
    );
    const completed = run.events.find((event) => event.type === 'run.completed');
    const errorEvent = run.events.find((event) => event.type === 'run.error');
    const assistant = [...run.events].reverse().find((event) => event.type === 'assistant.message');
    const isActive = !completed && !errorEvent;
    const statusClass = errorEvent ? 'error' : completed ? 'done' : isActive ? 'running' : 'done';
    const statusLabel = errorEvent ? '出错' : completed ? '完成' : '运行中';

    let html =
      `<div class="run ${statusClass}">` +
        `<div class="run-head">` +
          `<span class="live-dot"></span>` +
          `<span class="run-title">Agent 运行</span>` +
          `<span class="run-id">${escapeHtml(String(run.runId || '').slice(0, 8))}</span>` +
          `<span class="run-status">${statusLabel}</span>` +
        `</div>`;

    if (steps.length === 0 && isActive) {
      html += '<div class="step-note">等待模型响应…</div>';
    }
    html += `<div class="timeline">${steps.map(renderStep).join('')}</div>`;

    if (assistant) {
      html +=
        `<div class="answer-wrap">` +
          `<div class="answer-label">最终回答</div>` +
          `<div class="answer">${renderMarkdown(assistant.data && assistant.data.content)}</div>` +
        `</div>`;
    }

    if (errorEvent) {
      html += `<div class="run-error">${escapeHtml((errorEvent.data && errorEvent.data.error) || '运行失败')}</div>`;
    }

    if (completed) {
      const d = completed.data || {};
      html +=
        `<div class="run-foot">` +
          `<span>耗时 <code>${escapeHtml(formatDuration(d.elapsed_ms))}</code></span>` +
          `<span>轮次 <code>${escapeHtml(d.rounds)}</code></span>` +
          `<span>工具调用 <code>${escapeHtml(d.tool_calls)}</code></span>` +
        `</div>`;
    }
    if (errorEvent && errorEvent.data && errorEvent.data.elapsed_ms != null) {
      html +=
        `<div class="run-foot">` +
          `<span>耗时 <code>${escapeHtml(formatDuration(errorEvent.data.elapsed_ms))}</code></span>` +
        `</div>`;
    }

    html += '</div>';
    return html;
  }

  function buildItems() {
    const items = [];
    const runs = new Map();

    // @doc ** 事件只按 run_id 聚合；不要假设每条事件都紧跟在上一条后面，
    // 后台线程写入和浏览器轮询之间有延迟，run.started 可能和后续事件分批到达。
    const ensureRun = (runId) => {
      if (!runs.has(runId)) {
        const run = { kind: 'run', runId: String(runId || ''), events: [] };
        runs.set(runId, run);
        items.push(run);
      }
      return runs.get(runId);
    };

    for (const event of state.events) {
      if (event.type === 'user.message') {
        items.push({ kind: 'user', content: event.data && event.data.content, event });
        continue;
      }
      if (event.type === 'run.started') {
        ensureRun(event.run_id).events.push(event);
        continue;
      }
      const run = ensureRun(event.run_id);
      run.events.push(event);
    }
    return items;
  }

  function renderChat() {
    const items = buildItems();
    const atBottom = chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight < 140;

    const html = items.map((item) => {
      if (item.kind === 'user') {
        const ts = formatTime(item.event.ts);
        return (
          `<div class="msg-user" title="${escapeAttr(ts)}">` +
            escapeHtml(item.content || '') +
          `</div>`
        );
      }
      return renderRun(item);
    }).join('');

    messagesEl.innerHTML = html;
    emptyState.hidden = items.length > 0;
    if (state.running || atBottom) {
      chatEl.scrollTop = chatEl.scrollHeight;
    }
  }

  // ---------------- 状态与轮询 ----------------
  function renderSettings() {
    modelName.textContent = state.model || '-';
    toolName.textContent = state.tools.length ? state.tools.join(', ') : '-';
    searchName.textContent = state.webSearchEnabled
      ? '方舟内置'
      : (state.searchBackend === 'deepseek'
        ? 'DeepSeek 官方'
        : (state.tools.includes('web_search') ? '本地 web_search' : '关闭'));
    keySourceName.textContent = state.keySource || '-';
    searchKeyName.textContent = state.searchKeySource || '-';
    if (state.mode === 'demo') {
      modeBadge.textContent = '离线演示模式';
      modeBadge.className = 'badge demo';
    } else if (state.mode === 'live') {
      modeBadge.textContent = '火山方舟 API';
      modeBadge.className = 'badge live';
    } else {
      modeBadge.textContent = '加载中…';
      modeBadge.className = 'badge';
    }
  }

  function renderRunningUI() {
    statusDot.classList.toggle('running', state.running);
    statusDot.classList.toggle('error', !state.running && !!state.lastError);
    statusText.textContent = state.running ? '运行中' : (state.lastError ? '最近一次出错' : '空闲');
    sendBtn.disabled = state.running;
    sendBtn.textContent = state.running ? '运行中…' : '发送';
  }

  function updateHealthBanner(health) {
    if (!health) return;
    if (health.mode === 'demo') {
      showBanner(
        '离线演示模式：用本地模拟 LLM + 本地 web_search 工具演示完整 Harness 循环，不会访问火山方舟 API。',
        'warn'
      );
    } else if (!health.api_key_configured) {
      showBanner('后端未找到可用的火山方舟 API Key，真实对话不可用。请配置 ARK_API_KEY / 完整 HSYQ_KEY，或登录 Ark CLI 后重启。', 'warn');
    } else if (!health.ready) {
      showBanner('后端尚未就绪，请稍后再试。', 'warn');
    } else {
      hideBanner();
    }
    if (health.mode && !state.mode) state.mode = health.mode;
    if (health.model && !state.model) state.model = health.model;
    if (Array.isArray(health.tools) && state.tools.length === 0) state.tools = health.tools;
    if (typeof health.web_search_enabled === 'boolean') state.webSearchEnabled = health.web_search_enabled;
    if (health.key_source) state.keySource = health.key_source;
    if (health.search_backend) state.searchBackend = health.search_backend;
    if (health.search_key_source) state.searchKeySource = health.search_key_source;
    renderSettings();
  }

  function applySnapshot(data, replace) {
    const incoming = Array.isArray(data.events) ? data.events : [];
    if (replace) {
      state.events = incoming.slice();
    } else {
      const seen = new Set(state.events.map((event) => event.seq));
      for (const event of incoming) {
        if (!seen.has(event.seq)) {
          state.events.push(event);
          seen.add(event.seq);
        }
      }
      state.events.sort((a, b) => a.seq - b.seq);
    }
    state.seq = state.events.reduce((max, event) => Math.max(max, Number(event.seq) || 0), 0);
    state.running = !!data.running;
    state.activeRunId = data.active_run_id || null;
    state.lastError = data.last_error || null;
    if (data.mode) state.mode = data.mode;
    if (data.model) state.model = data.model;
    if (Array.isArray(data.tools)) state.tools = data.tools;
    if (typeof data.web_search_enabled === 'boolean') state.webSearchEnabled = data.web_search_enabled;
    if (data.key_source) state.keySource = data.key_source;
    if (data.search_backend) state.searchBackend = data.search_backend;
    if (data.search_key_source) state.searchKeySource = data.search_key_source;

    renderSettings();
    renderChat();
    renderRunningUI();
  }

  function schedulePoll(delay) {
    clearTimeout(state.pollTimer);
    state.pollTimer = setTimeout(pollOnce, delay);
  }

  async function pollOnce() {
    if (!state.sessionId || state.polling) return;
    const requestedSession = state.sessionId;
    state.polling = true;
    clearTimeout(state.pollTimer);
    try {
      const data = await api(`/api/sessions/${encodeURIComponent(requestedSession)}?after=${state.seq}`);
      // 新建对话/切换会话后，旧会话的在途轮询结果不能污染新会话。
      if (requestedSession === state.sessionId) applySnapshot(data, false);
    } catch (err) {
      if (requestedSession === state.sessionId) showToast('读取事件失败：' + err.message);
    } finally {
      state.polling = false;
    }
    if (state.running) schedulePoll(250);
  }

  async function loadSession(replace) {
    const requestedSession = state.sessionId;
    const data = await api(
      `/api/sessions/${encodeURIComponent(requestedSession)}?after=${replace ? 0 : state.seq}`
    );
    if (requestedSession !== state.sessionId) return;
    applySnapshot(data, !!replace);
    if (state.running) schedulePoll(250);
  }

  async function createSession() {
    const data = await api('/api/sessions', { method: 'POST' });
    state.sessionId = data.session_id;
    localStorage.setItem(STORAGE_KEY, state.sessionId);
    state.events = [];
    state.seq = 0;
    state.running = false;
    state.activeRunId = null;
    state.lastError = null;
    state.mode = data.mode || state.mode;
    state.model = data.model || state.model;
    state.tools = Array.isArray(data.tools) ? data.tools : state.tools;
    if (typeof data.web_search_enabled === 'boolean') state.webSearchEnabled = data.web_search_enabled;
    if (data.key_source) state.keySource = data.key_source;
    if (data.search_backend) state.searchBackend = data.search_backend;
    if (data.search_key_source) state.searchKeySource = data.search_key_source;
    renderSettings();
    renderChat();
    renderRunningUI();
    return data;
  }

  async function sendMessage() {
    if (state.running) {
      showToast('当前回答还在运行，请等它完成。');
      return;
    }
    const text = inputEl.value.trim();
    if (!text) return;

    sendBtn.disabled = true;
    sendBtn.textContent = '发送中…';
    try {
      if (!state.sessionId) await createSession();
      const data = await api(`/api/sessions/${encodeURIComponent(state.sessionId)}/messages`, {
        method: 'POST',
        body: JSON.stringify({ message: text }),
      });
      inputEl.value = '';
      autoGrow();
      state.running = true;
      state.activeRunId = data.run_id || null;
      state.lastError = null;
      renderRunningUI();
      pollOnce();
    } catch (err) {
      state.running = false;
      renderRunningUI();
      showToast(err.message);
      if (err.status === 404) {
        state.sessionId = '';
        localStorage.removeItem(STORAGE_KEY);
      }
    }
  }

  function autoGrow() {
    inputEl.style.height = 'auto';
    inputEl.style.height = Math.min(inputEl.scrollHeight, 150) + 'px';
  }

  async function newChat() {
    if (state.running && !window.confirm('当前对话还在运行，确定新建对话吗？')) return;
    clearTimeout(state.pollTimer);
    try {
      await createSession();
      showToast('已新建对话');
      inputEl.focus();
    } catch (err) {
      showToast('新建对话失败：' + err.message);
    }
  }

  async function init() {
    try {
      const health = await api('/api/health');
      state.health = health;
      updateHealthBanner(health);
      if (health.mode) state.mode = health.mode;
      if (health.model) state.model = health.model;
      if (Array.isArray(health.tools)) state.tools = health.tools;
      renderSettings();
    } catch (err) {
      showBanner('无法连接后端：' + err.message, 'warn');
    }

    if (state.sessionId) {
      try {
        await loadSession(true);
      } catch (err) {
        if (err.status === 404) {
          state.sessionId = '';
          localStorage.removeItem(STORAGE_KEY);
        } else {
          showToast('加载会话失败：' + err.message);
        }
      }
    }
    if (!state.sessionId) {
      try { await createSession(); } catch (err) { showToast('初始化会话失败：' + err.message); }
    }
    renderRunningUI();
    inputEl.focus();
  }

  // ---------------- 事件绑定 ----------------
  composer.addEventListener('submit', (event) => {
    event.preventDefault();
    sendMessage();
  });

  inputEl.addEventListener('input', autoGrow);
  inputEl.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      sendMessage();
    }
  });

  document.querySelectorAll('.example').forEach((button) => {
    button.addEventListener('click', () => {
      inputEl.value = button.getAttribute('data-example') || '';
      autoGrow();
      sendMessage();
    });
  });

  document.querySelectorAll('#newChatBtn, #topNewChatBtn').forEach((button) => {
    button.addEventListener('click', newChat);
  });

  $('reloadBtn').addEventListener('click', async () => {
    if (!state.sessionId) return;
    try {
      await loadSession(true);
      showToast('已重新加载事件');
    } catch (err) {
      showToast('重载失败：' + err.message);
    }
  });

  init();
})();
