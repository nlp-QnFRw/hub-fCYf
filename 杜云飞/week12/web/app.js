import {startRecorder, submitAudio} from "./audio.js";
import {traceCard, markdown, escapeHTML, exportMarkdown, figureCards, ledgerBar} from "./render.js";
import {Equipment, industryPicker, partKey} from "./equipment.js";
import {bindKnowledge, knowledgePage} from "./knowledge.js";
import {openLibrary} from "./manuals.js";

const $ = (selector, target = document) => target.querySelector(selector);
const root = $("#root");
const dialog = $("#dialog");
const lab = location.pathname === "/lab";
const mobile = matchMedia("(max-width:850px)");
const profiles = {
  customer: {icon:"▦", description:"设备故障 · 调试 · 资料查询", examples:["SV660N 报过流，先核对哪些信息？","MD500 变频器有哪些调试资料？","木工封边机有哪些自动化方案？"]},
  engineer: {icon:"⌁", description:"现场技术支持 · 成长体系", examples:["SV660 的 E201 报警有哪些排查资料？","伺服位置指令抖动如何定位？","有哪些工业现场 EMC 资料？"]},
  presales: {icon:"▤", description:"会议纪要 · 产品选型", examples:["木工封边机如何规划 PLC 和驱动方案？","运动控制方案怎样确认设备能力？","AM600 与 H5U 的选型资料有哪些？"]},
};
const modes = {chat:"AI 对话", learn:"成长体系", selection:"产品选型", meeting:"会议总结", knowledge:"问答知识库", ledger:"上下文账本", skills:"技能与竞品"};
const read = (key, fallback) => {
  try {
    const stored = JSON.parse(localStorage.getItem(key));
    return stored === null ? fallback : stored;
  }
  catch { return fallback; }
};
let sessions = read("automation.sessions.v1", []);
let customer = read("automation.customer.v1", {industry:"", machine:"", solution:"", devices:[]});
let role = lab ? "engineer" : read("automation.role.v1", "");
if (!(role in profiles)) role = "";
let mode = "chat", page = "chat", active = null, wizard = -1;
let meta, equipment, busy = false, showTrace = lab && !mobile.matches, showMenu = false, toastTimer;
let draft = "", scope = [], web = lab, recorder = null, recordingTimer, audioJob = false;
let activeRequest;
let industryQuery = "", voiceFrame;
let rigs = read("automation.rigs.v1", []);
customer.models = customer.models || [];
let meetingDraft = "", selectedLesson = "";
let completeLessons = read("automation.lessons.v1", []);
let skillsInfo = null, competitorInfo = null;
let skillsEnabled = read("automation.skills.v1", true);
let skillsBody = read("automation.skills_body.v1", true);

function save(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); }
  catch { toast("本机存储空间不足，本次内容仍保留在当前页面。"); }
}

function toast(message) {
  const box = $("#toast");
  box.textContent = message;
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {box.hidden = true;}, 4500);
}

function openDialog(title, body) {
  $("#dialog-body").innerHTML = `<h2>${escapeHTML(title)}</h2>${body}`;
  if (!dialog.open) dialog.showModal();
}

function image(name, className) {
  if (!meta.media.includes(name)) return "";
  return `<img class="${className}" src="/media/${name}" alt="" aria-hidden="true">`;
}

function landing() {
  return `<main class="landing">
    <section class="hero">${image("product-320.webp","hero-photo")}
      <p class="eyebrow">INOVANCE ASSISTANT</p>
      <h1>工业自动化<br>智能工作台</h1>
      <button class="secondary" data-library>查阅官方手册 ↗</button>
    </section>
    <div class="landing-head"><h2>请选择您的身份</h2><p>进入对应的工作空间</p></div>
    <div class="roles">${Object.entries(profiles).map(([id, profile]) =>
      `<button class="role-card" data-role="${id}">${image({customer:"hmi.webp",engineer:"plc.webp",presales:"servo.webp"}[id],"role-product")}<strong>${meta.roles[id]} <span class="arrow">↗</span></strong><p>${profile.description}</p></button>`
    ).join("")}</div>
  </main>`;
}

const steps = ["请选择您所在的行业","请输入您所在行业的机器","请输入您机器的方案","请选择您拥有的汇川设备"];
function wizardPage() {
  const [kind, label, field] = [
    ["select", "行业", "industry"], ["text", "机器", "machine"],
    ["text", "方案", "solution"], ["device", "设备", "devices"]
  ][wizard];
  let input = "";
  if (kind === "select") {
    input = `<label class="industry-search"><span>搜索或输入行业名称</span><input id="industry-search" type="text" value="${escapeHTML(industryQuery)}" maxlength="80" placeholder="例如 木工、包装或自定义行业"></label>
      <div id="industry-cards" class="industry-flow">${industryPicker(meta.industries,industryQuery,customer.industry)}</div>`;
  } else if (kind === "text") {
    input = `<textarea id="wizard-input" rows="3" maxlength="500" aria-label="${label}" placeholder="${wizard===1?"例如：板式家具封边机":"例如：EtherCAT 总线，PLC + 伺服与变频器"}">${escapeHTML(customer[field])}</textarea>`;
  } else {
    input = `<div class="setup-equipment"><div class="setup-visual">${image("servo.webp","setup-photo")}</div>
      <div><h2>按系列添加设备</h2><p>浏览全部产品系列，选择多个具体型号。也可以把设备组装为一台机器。</p>
      <button class="primary" data-action="profile-equipment">${customer.models.length?"继续选择":"打开产品目录"} →</button></div></div>
      <div class="setup-parts">${customer.models.map(part=>equipment.badge(part)).join("")}</div>`;
  }
  return `<main class="wizard wizard-step-${wizard}"><div class="wizard-steps" aria-label="设备档案步骤">${["行业","机器","方案","设备"].map((name,i)=>`<span class="${i===wizard?"current":i<wizard?"passed":""}"><b>${i+1}</b>${name}</span>`).join("")}</div>
    <h1>${steps[wizard]}</h1><p class="privacy">填写设备信息有助于缩小检索范围。设备档案只保存在这台设备上。当前步骤可跳过。</p>
    ${input}<div class="wizard-nav"><button class="quiet" data-wizard="back">返回</button><button class="secondary" data-wizard="skip">跳过</button><button class="primary" data-wizard="next">${wizard===3?"进入助手":"下一步"}</button></div></main>`;
}

function activeSession() {
  return sessions.find(item => item.id === active);
}

function currentAnswer() {
  const session = activeSession();
  return session && session.messages.filter(item => item.type === "assistant").slice(-1)[0];
}

function visibleTrace() {
  const answer = currentAnswer();
  return answer ? answer.events.map(traceCard).join("") : "";
}

function workbench() {
  const history = sessions.filter(item => item.role === role);
  const title = lab ? "本地检索实验台" : (page === "chat" ? modes[mode] : modes[page]);
  const nav = role === "engineer" ? ["chat","learn","knowledge"] : role === "presales" ? ["chat","selection","meeting"] : ["chat"];
  const chat = page === "chat";
  const home = chat && !active && !lab && mode==="chat";
  const customerLink = role === "customer" ? '<button class="secondary profile-link" data-action="edit-profile">我的设备档案</button>' : "";
  return `<div class="workspace ${showTrace?"":"compact-trace"} ${showMenu?"show-menu":""}">
    <aside class="sidebar" aria-label="会话与功能">
      <h2>${meta.roles[role]}</h2><p class="role-label">个人工作空间</p>
      <div class="side-actions"><button class="secondary wide" data-action="new">＋ 新建会话</button>${nav.map(id =>
        `<button class="quiet ${(chat?mode:page)===id?"active":""}" data-page="${id}">${modes[id]}</button>`).join("")}
        <div class="side-divider"></div>
        <button class="quiet ${page==="ledger"?"active":""}" data-page="ledger">上下文账本</button>
        <button class="quiet ${page==="skills"?"active":""}" data-page="skills">技能与竞品</button></div>
      <a class="topo-entry" href="/topology">设备拓扑工作台 ↗</a>
      <button class="quiet find-doc" data-library>手册与会话搜索 <kbd>Ctrl K</kbd></button>
      <span class="section-label">本机会话 · ${history.length}</span>
      <div class="history">${history.map(item => `<div class="session ${active===item.id?"selected":""}">
        <button class="session-open" data-session="${item.id}" title="${escapeHTML(item.title)}">${escapeHTML(item.title)}</button>
        <button class="icon" data-rename="${item.id}" aria-label="重命名会话">✎</button>
        <button class="icon" data-delete="${item.id}" aria-label="删除会话">×</button></div>`).join("") || '<div class="empty-small">还没有会话</div>'}</div>${customerLink}
    </aside>
    <main class="main">
      <header class="main-head"><button class="icon mobile-menu" data-action="menu" aria-label="打开会话侧栏">☰</button>
      <h1>${home?meta.roles[role]+"工作台":title}</h1><button class="quiet" data-library>查手册</button>${mode!=="chat"&&chat?'<button class="quiet" data-action="back-mode">返回入口</button>':""}
      <button class="secondary" aria-expanded="${showTrace}" data-action="trace">${showTrace?"收起证据":"查看证据"}</button></header>
      <div class="scroll ${home?"desk":""}" id="chat-scroll">${home ? dashboard(history) : chat ? conversation() : stagePage()}</div>${chat&&!home?composer():""}
      <nav class="dock"><button data-page="chat">首页</button><button data-library>手册</button>
        ${role==="customer"?'<button data-action="scope-equipment">设备</button>':nav.slice(1).map(id=>`<button data-page="${id}">${modes[id]}</button>`).join("")}
        <button data-action="menu">会话</button></nav>
    </main>
    <aside class="trace" aria-label="检索与生成轨迹">
      <div class="trace-head"><h2>检索与生成轨迹</h2><span class="trace-count">${meta.index.chunks} 段资料</span>
      <button class="icon mobile-menu" data-action="trace" aria-label="关闭证据">×</button></div>
      <div class="trace-scroll" id="trace-items">${visibleTrace() || '<p class="empty-small">发送问题后，这里会依次显示召回、融合排序、证据拼接和生成状态。</p>'}</div>
    </aside>
  </div>`;
}

function dashboard(history) {
  const tasks = {
    customer:[["设备档案","行业与机器信息","hmi","data-action=edit-profile"],["故障诊断","补充报警与工况","product-72","data-fill=我的设备出现报警，型号是"],["设备组合","选择型号与组装","plc","data-action=scope-equipment"]],
    engineer:[["现场诊断","记录报警与工况","product-72","data-fill=设备报故障，型号是"],["成长体系","学习课程与笔记","plc","data-page=learn"],["问答知识库","维护工程经验","hmi","data-page=knowledge"]],
    presales:[["产品选型","填写工况与轴数","servo","data-page=selection"],["会议总结","录音与方案整理","hmi","data-page=meeting"],["产品目录","查看系列与型号","plc","data-action=scope-equipment"]]
  };
  const recent = history.filter(row=>row.incident).slice(0,3);
  return `<section class="desk-content">
    <header><div class="overline">${profiles[role].description}</div>
    <h2>${{customer:"设备遇到了什么问题？",engineer:"今天要处理什么现场问题？",presales:"客户有哪些新需求？"}[role]}</h2></header>
    ${composer()}
    <a class="topo-banner" href="/topology"><strong>设备拓扑工作台</strong> ${role==="engineer"?"导入调试报告 · 核对轴配置 · 编辑连线":"拖拽设备 · 配置端口与网络"} ↗</a>
    <div class="task-grid">${tasks[role].map(([name,detail,picture,action])=>`<button ${action}>${image(picture+".webp","task-image")}<strong>${name}</strong><small>${detail}</small></button>`).join("")}</div>
    ${recent.length?`<h3>继续跟踪</h3>${recent.map(row=>`<button class="desk-row" data-session="${row.id}">${escapeHTML(row.title)}<span>${escapeHTML(row.incident.alarm||"待补报码")} →</span></button>`).join("")}`:""}
    <h3>常用查询</h3>${profiles[role].examples.map(q=>`<button class="desk-row" data-example="${escapeHTML(q)}">${escapeHTML(q)}<span>↗</span></button>`).join("")}
    </section>`;
}

function conversation() {
  const session = activeSession();
  const messages = session ? session.messages : [];
  if (!messages.length) {
    const examples = profiles[role].examples;
    return `<section class="stage-page intro"><div class="overline">${lab?"RAG 实时事件":meta.roles[role]}</div>
    <h2>${lab?"查看一次完整检索":"今天想解决什么问题？"}</h2>
    <p>${lab?"用示例发起检索，在右侧逐步展开候选片段和模型证据。":"可以从设备型号、故障现象、选型条件或学习主题开始。"}</p>
    <div class="examples">${examples.map(item => `<button class="example" data-example="${escapeHTML(item)}">${escapeHTML(item)}</button>`).join("")}</div></section>`;
  }
  return `<section class="conversation">${messages.map((item, index) => {
    if (item.type === "user") return `<article class="message user"><div class="message-label">你</div><div class="markdown"><p>${escapeHTML(item.text)}</p></div></article>`;
    const events = item.events || [];
    const skillEvent = events.find(entry => entry.stage === "skill");
    const ledgerEvent = events.find(entry => entry.stage === "ledger");
    const hitSkills = skillEvent && skillEvent.matched && skillEvent.matched.length
      ? `<span class="skill-badge" title="技能命中并加载正文">技能 · ${escapeHTML(skillEvent.matched.join("、"))}</span>` : "";
    const toolCount = events.filter(entry => entry.stage === "tool_call").length;
    const toolBadge = toolCount
      ? `<span class="tool-badge" title="本轮 Agent 实际调用的工具次数">工具 ×${toolCount}</span>` : "";
    const tokenBadge = ledgerEvent
      ? `<span class="token-badge" title="本轮输入上下文 token 估算">≈${Number(ledgerEvent.total || 0)} tokens · ${Number(ledgerEvent.percent || 0)}%</span>` : "";
    return `<article class="message assistant" data-message="${index}"><div class="message-label"><span>应用助手</span>${hitSkills}${toolBadge}${tokenBadge}
      <button class="quiet" data-export="${index}" ${item.text?"":"hidden"}>导出 Markdown</button></div>
      ${busy&&index===messages.length-1?'<div class="live-stage" role="status">正在识别问题…</div>':""}
      <div class="markdown answer-text">${markdown(item.text)}</div>
      <div class="answer-figures">${figureCards((item.events.find(entry=>entry.stage==="figures") || {}).figures)}</div>
      <div class="warning-text">${escapeHTML(item.notice||"")}</div></article>`;
  }).join("")}</section>`;
}

const caseFields = {model:"型号", axis:"故障轴", alarm:"报警码", phase:"触发阶段", symptoms:"现象", change:"近期变更"};

function incidentPanel() {
  const session = activeSession();
  const record = session && session.incident;
  if (!record) return "";
  const fields = Object.entries(caseFields).map(([key,label]) =>
    `<div><dt>${label}</dt><dd>${escapeHTML(record[key] || "待确认")}</dd></div>`);
  const options = record.phase ? [] : ["上电","使能","加速","减速","匀速"];
  return `<details class="incident" ${mobile.matches?"":"open"}>
    <summary>现场记录 · ${escapeHTML(record.model || "型号待确认")} · ${escapeHTML(record.alarm || record.symptoms || "排查中")}</summary>
    <dl>${fields.join("")}</dl>
    <div>${options.map(phase=>`<button class="quiet" data-phase="${phase}">${phase}时报</button>`).join("")}
    <button class="quiet" data-case="report">导出交接单</button>
    <button class="quiet" data-case="end">结束跟踪</button></div>
    </details>`;
}

function composer() {
  const selected = new Set(scope.map(partKey));
  const usedRigs = role==="customer" ? rigs.filter(rig=>rig.parts.every(part=>selected.has(partKey(part)))) : [];
  return `<div class="composer-wrap"><div id="incident-panel">${incidentPanel()}</div><form class="composer" id="composer">
    <textarea id="prompt" rows="2" maxlength="18000" aria-label="输入问题" placeholder="输入问题或描述现场现象…">${escapeHTML(draft)}</textarea>
    ${recorder?voiceMeter():""}
    ${scope.length?`<div class="scope-chips">${usedRigs.map(rig=>`<span class="part-tag scope-rig">▦ ${escapeHTML(rig.name)}</span>`).join("")}${scope.map(part=>equipment.badge(part)).join("")}</div>`:""}
    <div class="composer-actions"><button type="button" class="secondary equipment-trigger" data-action="scope-equipment" aria-label="选择设备型号"><span aria-hidden="true">▦</span> ${scope.length?`设备型号 · ${scope.length}`:"设备型号"}</button>
    <label class="check"><input id="web-search" type="checkbox" ${web?"checked":""}>联网检索</label>
    <button type="button" class="secondary" data-action="voice" ${audioJob?"disabled":""}>${recorder?"停止转写":"语音"}</button>
    <button class="primary" type="submit" ${recorder?"disabled":""}>${busy?"停止接收":"发送 ↑"}</button></div></form>
    <p class="composer-note">会话保存在本机。问题、现场记录和所选型号用于 DeepSeek 在线处理。语音转写使用小米 MiMo。</p></div>`;
}

function voiceMeter() {
  return `<div class="voice-meter"><span class="record-dot"></span><span>录音中</span><div class="voice-bars" aria-hidden="true">
    ${Array.from({length:25},()=>"<i></i>").join("")}</div><time data-voice-clock>00:00</time></div>`;
}

function activeForRole() {
  return activeSession() || sessions.find(item => item.role === role) || null;
}

function ledgerPage() {
  const history = sessions.filter(item => item.role === role);
  const session = activeSession() || history[0];
  const head = `<section class="stage-page ops-page"><div class="overline">Harness · 上下文账本</div><h2>每轮对话，窗口里装了什么</h2>
    <p class="ops-lead">按轮展示上下文组成与 token 估算：系统指令、技能索引（常驻）、技能正文（命中加载）、工具定义与工具返回（Agent 每调用一次就累积进下一轮输入）、检索证据、会话历史与本轮问题。估算口径：CJK 1.39 字/token、ASCII 2.86 字/token（与本周课程一致）；预算 64k，估算值不等于真实 tokenizer 计数。</p>`;
  if (!session) return `${head}<div class="ops-empty">还没有会话。先在「AI 对话」里提一个问题，再回来查看每轮的上下文组成。</div></section>`;
  const selector = `<label class="ops-select">切换会话<select id="ledger-session">${history.map(item =>
    `<option value="${item.id}" ${item.id===session.id?"selected":""}>${escapeHTML(item.title)}</option>`).join("")}</select></label>`;
  const turns = session.messages.map((message, index) => ({message, index})).filter(x => x.message.type === "assistant");
  const withLedger = turns.map(x => ({...x, ledger: (x.message.events || []).find(e => e.stage === "ledger"), skill: (x.message.events || []).find(e => e.stage === "skill")})).filter(x => x.ledger);
  const total = withLedger.reduce((sum, x) => sum + Number(x.ledger.total || 0), 0);
  const last = withLedger.length ? withLedger[withLedger.length - 1].ledger : null;
  const cards = `<div class="ops-stats">
    <div><span>当前会话</span><strong class="stat-text">${escapeHTML(session.title)}</strong><small>${turns.length} 轮问答 · ${escapeHTML(session.mode || "chat")}</small></div>
    <div><span>累计输入 tokens（估算）</span><strong>${total.toLocaleString()}</strong><small>${withLedger.length} 轮有账本记录</small></div>
    <div><span>最近一轮</span><strong>${last ? Number(last.total).toLocaleString() : "—"}</strong><small>${last ? `占 64k 预算 ${last.percent}%` : "暂无记录"}</small></div>
    <div><span>技能索引常驻</span><strong>${last ? Number((last.skill_summary || {}).index_chars || 0).toLocaleString() : "0"}<small class="unit"> 字符</small></strong><small>每轮固定开销</small></div>
  </div>`;
  if (!withLedger.length) return `${head}${selector}${cards}<div class="ops-empty">这个会话还没有账本记录（旧会话不回溯）。新提一个问题后，本轮会记录完整的上下文组成。</div></section>`;
  const cardsHtml = withLedger.map(({message, index, ledger, skill}, order) => {
    const userMessage = session.messages[index - 1];
    const question = userMessage && userMessage.type === "user" ? userMessage.text : "";
    const matched = skill && skill.matched && skill.matched.length;
    const toolCount = (message.events || []).filter(entry => entry.stage === "tool_call").length;
    const allowedTools = ((ledger.skill_summary || {}).tools || []).length;
    const toolText = toolCount ? `<span class="tool-badge">工具调用 ×${toolCount}</span>` : (allowedTools ? `<span class="token-badge">已授予 ${allowedTools} 个工具 · 未调用</span>` : "");
    const summary = matched
      ? `<span class="skill-badge">命中 ${escapeHTML(skill.matched.join("、"))} · 正文 ${Number(skill.body_chars || 0)} 字符</span>${toolText}`
      : `<span class="token-badge">仅常驻索引 · 未加载正文</span>`;
    const blocks = (ledger.breakdown || []).filter(b => b.tokens > 0).map(b => `<tr>
      <td><i class="seg-dot seg-${b.key}"></i>${escapeHTML(b.label)}</td>
      <td class="num">${Number(b.chars || 0).toLocaleString()}</td>
      <td class="num">${Number(b.tokens || 0).toLocaleString()}</td>
      <td class="num">${((b.tokens / ledger.total) * 100).toFixed(1)}%</td></tr>`).join("");
    return `<article class="turn-card">
      <header><div><span class="turn-index">第 ${order + 1} 轮</span><h3>${escapeHTML(question.slice(0, 72) || "（无问题文本）")}</h3></div>
        <div class="turn-total"><strong>${Number(ledger.total).toLocaleString()}</strong><span>tokens（估算）· ${ledger.percent}% / 64k</span></div></header>
      <div class="turn-meta">${summary}<span class="token-badge">模型 ${escapeHTML(ledger.model || "")}</span><span class="token-badge">历史 ${Number(ledger.history_count || 0)} 条</span><span class="token-badge">回答 ${Number((message.text || "").length).toLocaleString()} 字符</span></div>
      ${ledgerBar(ledger)}
      <details class="turn-detail" open><summary>分段明细（${(ledger.breakdown || []).filter(b => b.tokens > 0).length} 段）</summary>
        <table class="ledger-table"><thead><tr><th>组成块</th><th>字符</th><th>tokens（估算）</th><th>占比</th></tr></thead><tbody>${blocks}</tbody></table>
        <p class="ops-note">${escapeHTML(ledger.estimator || "")}。</p>
      </details>
    </article>`;
  }).join("");
  return `${head}${selector}${cards}<div class="turn-list">${cardsHtml}</div></section>`;
}

function skillsPage() {
  if (!skillsInfo || !competitorInfo) {
    return `<section class="stage-page ops-page"><div class="overline">Harness · 技能与竞品</div><h2>正在载入技能与竞品库…</h2><p class="ops-lead">读取 /api/skills 与 /api/competitors。</p></section>`;
  }
  const session = activeForRole();
  const lastLedger = session ? [...session.messages].reverse().map(m => (m.events || []).find(e => e.stage === "ledger")).find(Boolean) : null;
  const matched = lastLedger && lastLedger.skill_summary ? lastLedger.skill_summary.matched || [] : [];
  const lastSummary = (lastLedger && lastLedger.skill_summary) || {};
  const hitInfo = !session
    ? `<div class="hit-box idle">还没有会话：在对话框里直接指挥即可，例如“帮我更新一下西门子竞品库”。命中 triggers 后模型会拿到正文与可调用工具。</div>`
    : matched.length
      ? `<div class="hit-box hit">最近一轮（${escapeHTML(session.title)}）命中 <strong>${escapeHTML(matched.join("、"))}</strong>：技能索引 ${Number(lastSummary.index_chars || 0)} 字符 + 正文 ${Number(lastSummary.body_chars || 0)} 字符${Array.isArray(lastSummary.tools) ? `；Agent 获准调用 ${lastSummary.tools.length} 个工具（${escapeHTML(lastSummary.tools.join("、") || "无")}），实际调用次数见轨迹「工具调用」卡片与消息徽标` : "（旧会话记录：未包含工具信息）"}。</div>`
      : `<div class="hit-box idle">最近一轮（${escapeHTML(session.title)}）只带了常驻索引，没有命中技能正文，也没有工具可用。可以问一个含触发词的问题（例如“西门子 V90 替换方案”或“更新西门子竞品库”）。</div>`;
  const tryActions = `<div class="agent-actions"><span>在对话框直接指挥 Agent：</span>
      <button type="button" class="quiet" data-example="现在竞品库是什么状态？需要更新吗？">查竞品库状态</button>
      <button type="button" class="quiet" data-example="帮我更新一下西门子竞品库，并告诉我这次抓取结果">更新西门子竞品库</button>
      <button type="button" class="quiet" data-example="查一下西门子 SINAMICS S200 伺服，并给替换成汇川的方案">查 S200 并给替换方案</button>
      <button type="button" class="quiet" data-example="查一下西门子 SINAMICS V90 伺服，并给替换成汇川的方案">查 V90 并给替换方案</button>
      <button type="button" class="quiet" data-example="请派一个子代理，用竞品库核验西门子 SINAMICS V90 的供电电压，给我来源链接。">让子代理核验 V90</button>
    </div>`;
  const skillCards = skillsInfo.items.map(skill => `<article class="skill-card">
      <header><div><span class="overline">SKILL.md</span><h3>${escapeHTML(skill.name)}</h3></div><span class="pill">v${escapeHTML(skill.version)}</span></header>
      <p class="skill-desc">${escapeHTML(skill.description)}</p>
      <p class="muted">何时用：${escapeHTML(skill.when_to_use)}</p>
      <div class="chips">${(skill.triggers || "").split(/[,，、\s]+/).filter(Boolean).map(term => `<span class="chip">${escapeHTML(term)}</span>`).join("")}</div>
      <p class="skill-cost">正文 ${Number(skill.body_chars).toLocaleString()} 字符 · ≈ ${Number(skill.body_tokens || 0)} tokens${skill.references && skill.references.length ? ` · references：${skill.references.map(escapeHTML).join("、")}` : ""}</p>
      <p class="skill-cost">对话中可调用工具（${Number((skill.tools || []).length)}）：${(skill.tools || []).map(name => `<code>${escapeHTML(name)}</code>`).join("、") || "（此技能未声明工具）"}</p>
      <details class="skill-body-fold"><summary>查看 SKILL.md 正文（命中后才进窗口）</summary><pre class="skill-body">${escapeHTML(skill.body)}</pre></details>
    </article>`).join("");
  const products = competitorInfo.products || [];
  const compareCards = ((competitorInfo.mappings || {}).comparisons || []).map(item => {
    const refs = (competitorInfo.mappings || {}).inovance_ref || {};
    const inovance = (item.inovance_ref || []).map(id => refs[id] ? refs[id].series : id).join(" / ");
    return `<article class="compare-card">
      <header><h3>${escapeHTML(item.siemens_series)} → ${escapeHTML(inovance)}</h3><span class="verdict ${/部分|重新/.test(item.verdict) ? "warn" : ""}">${escapeHTML(item.verdict)} · 置信度${escapeHTML(item.confidence)}</span></header>
      <div class="compare-grid">
        <div><h4>西门子要点</h4><ul>${(item.siemens_edge || []).map(x => `<li>${escapeHTML(x)}</li>`).join("")}</ul></div>
        <div><h4>汇川要点</h4><ul>${(item.inovance_edge || []).map(x => `<li>${escapeHTML(x)}</li>`).join("")}</ul></div>
      </div>
      <div class="compare-risks"><h4>风险与待核验</h4><ul>${(item.risks || []).map(x => `<li>${escapeHTML(x)}</li>`).join("")}</ul></div>
      <details><summary>迁移步骤（${(item.migration_steps || []).length} 步）</summary><ol>${(item.migration_steps || []).map(x => `<li>${escapeHTML(x)}</li>`).join("")}</ol></details>
    </article>`;
  }).join("");
  const routes = ((competitorInfo.mappings || {}).replacement_routes || []).map(route => `<article class="route-card">
      <h4>${escapeHTML(route.scenario)}</h4>
      <p class="route-pick">推荐：${(route.recommend || []).map(escapeHTML).join(" + ")}</p>
      <p class="muted">${escapeHTML(route.why)}</p>
      <p class="risk-line">风险：${escapeHTML(route.risk)}</p>
      <p class="verify-line">验收：${(route.verify || []).join("；")}</p>
    </article>`).join("");
  return `<section class="stage-page ops-page">
    <div class="overline">Harness · 技能与竞品</div><h2>技能加载与西门子竞品库</h2>
    <p class="ops-lead">技能不是固定文件：命中 triggers 后，模型拿到 SKILL.md 的操作步骤 + harness 提供的工具（Function Calling），在对话里自己决定调用顺序去查状态、抓取更新、查参数、读报告。下方可切换开关做 A/B 对照。</p>
    <section class="ops-section">
      <div class="ops-section-head"><h3>① 技能（渐进式披露 + 对话工具）</h3><span class="pill">${skillsInfo.items.length} 个技能</span></div>
      <div class="skill-controls">
        <label class="check-line"><input type="checkbox" id="skills-enabled-toggle" ${skillsEnabled ? "checked" : ""}><span>启用技能索引（常驻）</span></label>
        <label class="check-line"><input type="checkbox" id="skills-body-toggle" ${skillsBody ? "checked" : ""}><span>命中后加载正文并授予工具（关闭=只留索引、无工具）</span></label>
        <span class="cost-tag">索引常驻 ${Number(skillsInfo.index_chars).toLocaleString()} 字符 · ≈ ${Number(skillsInfo.index_tokens || 0)} tokens / 轮</span>
      </div>
      ${hitInfo}
      ${tryActions}
      <details class="index-fold"><summary>常驻索引文本（每轮都付）</summary><pre class="index-block">${escapeHTML(skillsInfo.index)}</pre></details>
      <div class="skills-grid">${skillCards}</div>
    </section>
    <section class="ops-section">
      <div class="ops-section-head"><h3>② 西门子竞品库（${products.length} 个系列）</h3><span class="pill">快照 ${escapeHTML(competitorInfo.updated_at || "")}</span><span class="pill">抓取 ${escapeHTML(competitorInfo.last_fetch_at || "未抓取")}</span></div>
      <div class="product-grid">${products.map(product => {
        const image = product.image_url ? `<img class="comp-image" src="${escapeHTML(product.image_url)}" alt="${escapeHTML(product.series)}" loading="lazy">` : `<div class="comp-image missing">官方页面未采集到产品图</div>`;
        const life = product.lifecycle || {};
        const specs = product.specs || {};
        const specEntries = [["power_range","功率"],["voltage","电压"],["comms","通讯"],["control","控制"],["display","显示"],["memory","内存"],["io","IO"],["software","软件"],["safety","安全"]]
          .filter(([key]) => specs[key]).map(([key, label]) => `<div><dt>${label}</dt><dd>${escapeHTML(specs[key])}</dd></div>`).join("");
        const allSpecs = Object.entries(specs).map(([key, value]) => `<tr><th>${escapeHTML(key)}</th><td>${escapeHTML(String(value))}</td></tr>`).join("");
        return `<article class="product-card">
          ${image}
          <div class="product-body">
            <div class="product-tags"><span class="pill">${escapeHTML(product.category_cn)}</span><span class="life-badge ${life.status === "phase_out_announced" ? "warn" : ""}">${escapeHTML(life.label || life.status || "生命周期未知")}</span></div>
            <h4>${escapeHTML(product.series)}</h4>
            <p class="product-pos">${escapeHTML(product.positioning || "")}</p>
            <dl class="spec-list">${specEntries}</dl>
            <details><summary>全部规格与来源</summary><table class="spec-table"><tbody>${allSpecs}</tbody></table>
              ${(product.sources || []).map(source => `<p class="source-line"><a href="${escapeHTML(source.url)}" target="_blank" rel="noopener">${escapeHTML(source.title)}</a> · ${source.http_status === 200 ? "已抓取" : escapeHTML(source.error || "未抓取")}${source.content_hash ? ` · hash ${escapeHTML(source.content_hash)}` : ""}</p>`).join("")}
              ${life.note ? `<p class="ops-note">生命周期：${escapeHTML(life.note)}</p>` : ""}</details>
          </div>
        </article>`;
      }).join("")}</div>
    </section>
    <section class="ops-section">
      <div class="ops-section-head"><h3>③ 竞品对比（西门子 vs 汇川）</h3><span class="pill">${((competitorInfo.mappings || {}).comparisons || []).length} 组</span></div>
      <div class="compare-grid-wrap">${compareCards}</div>
    </section>
    <section class="ops-section">
      <div class="ops-section-head"><h3>④ 场景化替换方案</h3></div>
      <div class="route-grid">${routes}</div>
    </section>
  </section>`;
}

function tokenBarStyle() { return ""; }

async function loadOpsData() {
  try {
    const [skillsResponse, competitorResponse] = await Promise.all([fetch("/api/skills"), fetch("/api/competitors")]);
    if (!skillsResponse.ok || !competitorResponse.ok) throw new Error("HTTP " + skillsResponse.status + "/" + competitorResponse.status);
    skillsInfo = await skillsResponse.json();
    competitorInfo = await competitorResponse.json();
    if (page === "skills") render();
  } catch (error) {
    toast("技能与竞品数据载入失败：" + error.message);
  }
}

function stagePage() {
  if (page === "ledger") return ledgerPage();
  if (page === "skills") return skillsPage();
  if (page==="knowledge") return knowledgePage();
  if (page === "learn") {
    return `<section class="stage-page"><div class="overline">应用工程师</div><h2>成长体系</h2><p>按基础、控制和现场排障学习。打开课题可生成可导出的讲义。</p>
    ${meta.courses.map(module => `<article class="module"><h3>${module.title}</h3>${module.lessons.map(
      lesson => `<button class="lesson" data-lesson="${lesson}">${lesson} ${completeLessons.includes(lesson)?'<span class="module-done">· 已生成讲义</span>':""}</button>`).join("")}</article>`).join("")}</section>`;
  }
  if (page === "selection") {
    return `<section class="stage-page"><div class="overline">售前工程师</div><h2>产品选型</h2><p>提交工况和规模，让助手检索候选系列、说明取舍并列出待补参数。</p>
    <form id="selection-form" class="form-grid"><div class="full selection-industries"><label>选择或输入行业<input name="industry" id="selection-industry" type="text" maxlength="80" placeholder="搜索或输入行业"></label>
    <div id="selection-industry-cards" class="industry-flow">${industryPicker(meta.industries,"","")}</div></div>
    <label>机械设备<input name="machine" type="text" required maxlength="140" placeholder="例如：木工封边机"></label>
    <label>产线或设备规模<input name="scale" type="text" maxlength="120" placeholder="例如：2 台 / 12 m每分钟"></label>
    <label>运动轴数<input name="axes" type="number" min="0" max="10000" step="1" placeholder="例如：8"></label>
    <label class="full">供电、协议、节拍与其他要求<textarea name="details" maxlength="1250" placeholder="例如：EtherCAT，三相 380 V"></textarea></label>
    <div class="full"><button class="primary">生成选型建议</button></div></form></section>`;
  }
  return `<section class="stage-page record-page"><div class="overline">售前工程师</div><h2>会议总结</h2>
    <p>参与者知情后点击开始。停止录音后自动转写，再生成需求、竞品记录、行动项与方案草案。</p>
    <div class="record-controls"><button class="primary" data-action="meeting-record" ${audioJob?"disabled":""}>${recorder?"停止录音":"开始录音"}</button>
    <label class="secondary">导入音频<input id="audio-file" type="file" accept=".wav,.mp3,.m4a,.flac,.ogg,audio/*" ${audioJob?"disabled":""}></label></div>
    ${recorder?voiceMeter():""}
    <label>会议文字<textarea id="meeting-text" maxlength="17500" placeholder="也可以直接粘贴会议文字…">${escapeHTML(meetingDraft)}</textarea></label>
    <div class="record-controls"><button class="secondary" data-action="meeting-summary" ${audioJob||recorder?"disabled":""}>生成会议纪要与方案</button></div>
    <p class="composer-note">录音用于 MiMo 转写，会议文字用于 DeepSeek 总结。录音每段最长 5 分钟。</p></section>`;
}

function render() {
  $("#profile").hidden = !role && wizard < 0;
  $("#lab-link").textContent = lab ? "返回首页 ↗" : "检索实验台 ↗";
  $("#lab-link").href = lab ? "/" : "/lab";
  $("#eval-link").hidden = !lab;
  root.innerHTML = wizard >= 0 ? wizardPage() : role ? workbench() : landing();
  root.removeAttribute("aria-busy");
  if (page==="knowledge" && role==="engineer") bindKnowledge();
}

function scrollChat() {
  const scroll = $("#chat-scroll");
  if (scroll) scroll.scrollTop = scroll.scrollHeight;
}

function guard() {
  if (busy || recorder || audioJob) {
    toast("请等待当前生成或录音处理完成。");
    return false;
  }
  return true;
}

function choose(id) {
  if (!guard()) return;
  role = id;
  mode = page = "chat";
  active = null;
  draft = "";
  scope = id==="customer" ? [...customer.models] : [];
  showMenu = false;
  wizard = id==="customer" && !read("automation.onboarded", false) ? 0 : -1;
  industryQuery = "";
  if (!lab) save("automation.role.v1", role);
  render();
}

function pickPage(id) {
  if (!guard()) return;
  const opsPage = id === "ledger" || id === "skills";
  if (!opsPage) {
    active = null;
    mode = page = id;
    scope = role === "customer" ? [...customer.models] : [];
    web = lab || id === "learn";
  } else {
    page = id;
  }
  selectedLesson = "";
  showMenu = false;
  draft = "";
  render();
  if (id === "skills" && !skillsInfo) loadOpsData();
}

function wizardAction(action) {
  const input = $("#wizard-input");
  const key = ["industry","machine","solution","devices"][wizard];
  if (action==="back") {
    if (wizard===0 && !read("automation.onboarded",false)) {
      role = "";
      save("automation.role.v1",role);
    }
    wizard--;
  } else {
    if (input && action==="next") customer[key] = input.value.trim();
    if (wizard===0 && action==="next" && !customer.industry && industryQuery.trim()) customer.industry = industryQuery.trim();
    if (wizard===3) {
      save("automation.onboarded",true);
      wizard = -1;
      scope = [...customer.models];
    } else wizard++;
    save("automation.customer.v1",customer);
  }
  render();
}

function currentTrace() {
  const box = $("#trace-items");
  if (box) box.innerHTML = visibleTrace();
}

function addTrace(entry, item) {
  item.events.push(entry);
  const box = $("#trace-items");
  if (box) box.insertAdjacentHTML("beforeend",traceCard(entry));
}

async function streamAsk(question) {
  if (!question.trim() || !guard()) return;
  const text = question.trim();
  let session = activeSession();
  if (!session) {
    const id = Array.from(crypto.getRandomValues(new Uint32Array(4)), value=>value.toString(16)).join("-");
    session = {id, title:text.slice(0,27), role, mode, messages:[]};
    sessions.unshift(session);
    active = session.id;
  }
  session.models = [...scope];
  const history = session.messages.slice(session.historyStart || 0).filter(item => item.type==="user").slice(-4).map(item => item.text.slice(0,380));
  const response = {type:"assistant", text:"", events:[], notice:""};
  session.messages.push({type:"user", text}, response);
  page = "chat";
  draft = "";
  busy = true;
  activeRequest = new AbortController();
  render();
  currentTrace();
  scrollChat();
  const article = $(".message.assistant:last-child");
  let done = false;
  try {
    const request = await fetch("/api/ask", {
      signal:activeRequest.signal,
      method:"POST", headers:{"Content-Type":"application/json","X-Workbench-Request":"1"},
      body:JSON.stringify({question:text,role,mode,models:scope,history,web,incident:session.incident,skills:skillsEnabled,skills_body:skillsBody}),
    });
    if (!request.ok) throw new Error(`工作流请求失败 · HTTP ${request.status}`);
    const reader = request.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const part = await reader.read();
      if (part.done) break;
      buffer += decoder.decode(part.value, {stream:true});
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const item = JSON.parse(line);
        if (item.kind==="stage") {
          addTrace(item,response);
          $(".live-stage",article).textContent = item.title;
          if (item.stage==="tool_result") {
            const result = {ok: item.ok !== false, duration_ms: Number(item.duration_ms || 0)};
            const callEvent = response.events.find(entry => entry.stage === "tool_call" && entry.call_id === item.call_id);
            if (callEvent) callEvent.result = result;
            const callCard = [...document.querySelectorAll('#trace-items .trace-item[data-stage="tool_call"]')]
              .find(el => el.dataset.call === item.call_id);
            const status = callCard && callCard.querySelector(".stage-status");
            if (status) {
              status.textContent = `${result.ok ? "已完成" : "失败"} · ${result.duration_ms} ms`;
              status.classList.toggle("failed", !result.ok);
            }
          }
          if (item.stage==="incident") {
            if (item.reset) {
              session.historyStart = session.messages.length - 2;
            }
            session.incident = item.snapshot;
            $("#incident-panel").innerHTML = incidentPanel();
          }
          if (item.stage==="figures") $(".answer-figures",article).innerHTML = figureCards(item.figures);
        }
        if (item.kind==="ledger") {
          response.ledger = item;
          response.events = response.events.filter(entry => entry.stage !== "ledger");
          const oldLedger = $("#trace-items .trace-item[data-stage=\"ledger\"]");
          if (oldLedger) oldLedger.remove();
          addTrace({...item, stage:"ledger", title:`上下文账本${item.round ? ` · 第 ${item.round} 轮` : ""}`}, response);
        }
        if (item.kind==="answer") response.text += item.text;
        if (item.kind==="notice") response.notice = item.text;
        if (item.kind==="done") {
          done = true;
          const finalStage = response.events.find(entry=>entry.stage==="generate");
          if (finalStage && item.status && finalStage.status==="生成中") {
            finalStage.status = item.status;
            const status = $('[data-stage="generate"] .stage-status');
            if (status) status.textContent = item.status;
          }
        }
      }
      if (response.text) $(".answer-text",article).innerHTML = markdown(response.text);
      const area = $("#chat-scroll");
      if (area.scrollHeight - area.scrollTop - area.clientHeight < 360) scrollChat();
    }
    if (!done) response.notice = "连接中断，已保留收到的内容。";
    if (mode==="learn" && selectedLesson && done && response.text && !response.notice) {
      completeLessons = [...new Set([...completeLessons,selectedLesson])];
      save("automation.lessons.v1",completeLessons);
    }
  } catch (error) {
    response.notice = error.name==="AbortError" ? "已停止接收，保留已收到的内容。" : error.message;
  } finally {
    busy = false;
    activeRequest = null;
    const stage = $(".live-stage",article);
    if (stage) stage.remove();
    save("automation.sessions.v1",sessions);
    $(".warning-text",article).textContent = response.notice;
    if (!response.text) $(".answer-text",article).textContent = "";
    $("[data-export]",article).hidden = !response.text;
    $("#composer .primary").disabled = false;
    $("#composer .primary").textContent = "发送 ↑";
    if (page === "chat") { render(); scrollChat(); }
  }
}

async function useAudio(blob, name, meeting) {
  audioJob = true;
  render();
  toast("正在使用 MiMo 转写…");
  try {
    const text = await submitAudio(blob,name);
    if (!text) throw new Error("转写为空，请确认录音中有人声。");
    if (meeting) meetingDraft = text.slice(0,17500);
    else draft = [draft,text].filter(Boolean).join("\n");
    toast("转写完成");
    return true;
  } catch (error) {
    toast(error.message);
    return false;
  } finally {
    audioJob = false;
    render();
  }
}

async function toggleRecord(meeting) {
  if (busy || audioJob) return;
  if (recorder) {
    const current = recorder;
    recorder = null;
    audioJob = true;
    clearInterval(recordingTimer);
    cancelAnimationFrame(voiceFrame);
    try {
      const audio = await current.stop();
      const success = await useAudio(audio,"recording.wav",meeting);
      if (meeting && success) await summarize();
    } catch (error) {
      audioJob = false;
      render();
      toast(error.message);
    }
    return;
  }
  audioJob = true;
  try {
    recorder = await startRecorder();
    const started = Date.now();
    recordingTimer = setInterval(() => {
      const seconds = Math.floor((Date.now()-started)/1000);
      const clock = $("[data-voice-clock]");
      if (clock) clock.textContent = `${String(Math.floor(seconds/60)).padStart(2,"0")}:${String(seconds%60).padStart(2,"0")}`;
      if (seconds >= 300) toggleRecord(meeting);
    }, 500);
    const paint = () => {
      if (!recorder) return;
      const bars = document.querySelectorAll(".voice-bars i");
      const levels = recorder.levels(bars.length);
      bars.forEach((bar,i) => {bar.style.transform = `scaleY(${levels[i]})`;});
      voiceFrame = requestAnimationFrame(paint);
    };
    voiceFrame = requestAnimationFrame(paint);
    toast(meeting?"会议录音已开始":"录音已开始");
  } catch (error) {
    toast(error.message);
  } finally {
    audioJob = false;
    render();
  }
}

function summarize() {
  if (!meetingDraft.trim()) return toast("请先录音、导入音频或输入会议文字。");
  return streamAsk("请整理以下会议，记录客户设备、需求、竞品与行动项，并生成方案草案。\n\n" + meetingDraft);
}

$("#brand").onclick = $("#profile").onclick = () => {
  if (!guard()) return;
  if (lab) {
    location.href = "/";
    return;
  }
  wizard = -1;
  role = "";
  save("automation.role.v1","");
  render();
};

function library(file, number) {
  if (!guard()) return;
  openLibrary(dialog, sessions.filter(row=>row.role===role), id=>{
    const buttons = root.querySelectorAll("[data-session]");
    const target = Array.from(buttons).find(button=>button.dataset.session===id);
    if (target) target.click();
  },file,number);
}

document.addEventListener("keydown", event=>{
  if ((event.ctrlKey||event.metaKey) && event.key.toLowerCase()==="k" && !document.querySelector("dialog[open]")) {
    event.preventDefault();
    library();
  }
});

root.addEventListener("click", async event => {
  const button = event.target.closest("button");
  if (!button) return;
  const item = button.dataset;
  if (item.library!==undefined) return library();
  if (item.fill && guard()) {
    draft = draft || item.fill;
    $("#prompt").value = draft;
    $("#prompt").focus();
    return;
  }
  if (item.role) return choose(item.role);
  if (item.wizard) return wizardAction(item.wizard);
  if (item.industry) {
    if (button.closest("#selection-industry-cards")) {
      $("#selection-industry").value = item.industry;
      $("#selection-industry-cards").innerHTML = industryPicker(meta.industries,"",item.industry);
    } else {
      customer.industry = item.industry;
      $("#industry-cards").innerHTML = industryPicker(meta.industries,industryQuery,customer.industry);
    }
    return;
  }
  if (item.page) return pickPage(item.page);
  if (item.session && guard()) {
    active = item.session;
    mode = activeSession().mode;
    page = "chat";
    scope = activeSession().models || (role==="customer" ? [...customer.models] : []);
    showMenu = false;
    draft = "";
    render();
    scrollChat();
    return;
  }
  if (item.rename && guard()) {
    const session = sessions.find(entry => entry.id===item.rename);
    openDialog("重命名会话", `<form id="rename-form"><input type="text" name="title" value="${escapeHTML(session.title)}" maxlength="55" required><button class="primary">保存</button></form>`);
    $("#rename-form").onsubmit = input => {
      input.preventDefault();
      session.title = new FormData(input.target).get("title").trim() || session.title;
      save("automation.sessions.v1",sessions);
      dialog.close();
      render();
    };
    return;
  }
  if (item.delete && guard()) {
    openDialog("删除本机会话", '<p>会话和该会话的轨迹将从本机移除。</p><button class="primary" id="confirm-delete">删除会话</button>');
    $("#confirm-delete").onclick = () => {
      sessions = sessions.filter(entry => entry.id!==item.delete);
      if (active===item.delete) active = null;
      save("automation.sessions.v1",sessions);
      dialog.close();
      render();
    };
    return;
  }
  if (item.example) return streamAsk(item.example);
  if (item.phase) {
    if (!guard()) return;
    draft = `${item.phase}时报。${draft}`;
    $("#prompt").value = draft;
    $("#prompt").focus();
    return;
  }
  if (item.case && guard()) {
    const session = activeSession();
    if (item.case==="end") {
      session.incident = null;
      session.historyStart = session.messages.length;
      save("automation.sessions.v1",sessions);
      $("#incident-panel").innerHTML = "";
      return;
    }
    const fields = Object.entries(caseFields).map(([key,label])=>`- ${label} · ${session.incident[key] || "待确认"}`);
    const turns = session.messages.slice(session.historyStart || 0);
    const notes = turns.filter(row=>row.type==="user").map(row=>`- ${row.text}`);
    const last = turns[turns.length-1];
    const text = ["## 用户报告（待核实）",...fields,"","## 历次补充",...notes,"","## 最近一次助手建议",last.text,last.notice].join("\n");
    return exportMarkdown("现场交接单",{...last,text});
  }
  if (item.lesson) {
    selectedLesson = item.lesson;
    return streamAsk(`生成《${item.lesson}》学习讲义，包含原理、产品实践、仿真实验和自测题。`);
  }
  if (item.export !== undefined) {
    const session = activeSession();
    return exportMarkdown(session.title,session.messages[Number(item.export)]);
  }
  if (item.ref) {
    const article = button.closest("[data-message]");
    if (article && item.ref.startsWith("F")) {
      const card = article.querySelector(`[data-figure="${item.ref}"]`);
      if (card) {
        card.scrollIntoView({block:"nearest",behavior:"smooth"});
        card.querySelector("a").focus({preventScroll:true});
      }
      return;
    }
    const session = activeSession();
    const message = session && article && session.messages[Number(article.dataset.message)];
    const context = message && message.events.find(entry=>entry.stage==="context");
    const source = context && context.sources.find(entry=>entry.ref===item.ref);
    if (!source) return;
    const target = source.download || source.url;
    const link = /^https:\/\//.test(target||"") ? `<a href="${escapeHTML(target)}" target="_blank" rel="noopener noreferrer">${source.download?"官网下载 PDF":"打开原始资料"} ↗</a>` : "";
    openDialog(source.title,`<p>${escapeHTML(source.page?`第 ${source.page} 页 · ${source.section}`:source.section)}</p><p>${escapeHTML(source.content)}</p>${link}`);
    if (source.source==="official" && source.filename && source.filename.endsWith(".pdf")) {
      const view = document.createElement("button");
      view.className = "primary";
      view.textContent = "查看引用原页";
      view.onclick = ()=>library(source.filename,source.page||1);
      $("#dialog-body").append(view);
    }
    return;
  }
  switch (item.action) {
    case "new": return pickPage("chat");
    case "edit-profile": if (guard()) {wizard=0;industryQuery="";return render();} return;
    case "profile-equipment": if (guard()) equipment.start("profile",customer.models,rigs); return;
    case "scope-equipment": if (guard()) equipment.start("scope",scope,rigs); return;
    case "back-mode": return pickPage(mode);
    case "trace":
      showTrace = !showTrace;
      $(".workspace").classList.toggle("compact-trace",!showTrace);
      $(".main-head [data-action=trace]").textContent = showTrace?"收起证据":"查看证据";
      $(".main-head [data-action=trace]").setAttribute("aria-expanded",showTrace);
      return;
    case "menu":
      showMenu = !showMenu;
      $(".workspace").classList.toggle("show-menu",showMenu);
      return;
    case "voice": return toggleRecord(false);
    case "meeting-record": return toggleRecord(true);
    case "meeting-summary": return summarize();
  }
});

root.addEventListener("submit", event => {
  if (event.target.id==="composer") {
    event.preventDefault();
    if (activeRequest) return activeRequest.abort();
    streamAsk(draft);
  }
  if (event.target.id==="selection-form") {
    event.preventDefault();
    const form = new FormData(event.target);
    const details = [["行业","industry"],["设备","machine"],["规模","scale"],["轴数","axes"],["要求","details"]]
      .map(([label,key])=>`${label}：${form.get(key)||"待确认"}`).join("\n");
    web = true;
    streamAsk("请根据下列工况给出通用自动化设备选型建议。\n"+details);
  }
});

root.addEventListener("input",event => {
  if (event.target.id==="industry-search") {
    industryQuery = event.target.value;
    $("#industry-cards").innerHTML = industryPicker(meta.industries,industryQuery,customer.industry);
  }
  if (event.target.id==="selection-industry") {
    $("#selection-industry-cards").innerHTML = industryPicker(meta.industries,event.target.value,event.target.value);
  }
  if (event.target.id==="prompt") draft = event.target.value;
  if (event.target.id==="meeting-text") meetingDraft = event.target.value;
});
root.addEventListener("change", async event => {
  const input = event.target;
  if (input.id==="ledger-session") { active = input.value; render(); return; }
  if (input.id==="skills-enabled-toggle") { skillsEnabled = input.checked; save("automation.skills.v1", skillsEnabled); render(); return; }
  if (input.id==="skills-body-toggle") { skillsBody = input.checked; save("automation.skills_body.v1", skillsBody); render(); return; }
  if (input.id==="web-search") web = input.checked;
  if (input.id==="audio-file" && input.files[0] && guard()) await useAudio(input.files[0],input.files[0].name,true);
});
root.addEventListener("keydown", event => {
  if (event.target.id==="prompt" && event.key==="Enter" && !event.shiftKey && !event.isComposing && event.keyCode!==229) {
    event.preventDefault();
    streamAsk(draft);
  }
});

async function startup() {
  try {
    const response = await fetch("/api/meta");
    if (!response.ok) throw new Error();
    meta = await response.json();
    equipment = new Equipment($("#equipment-dialog"), meta, (target,models,updatedRigs) => {
      rigs = updatedRigs;
      save("automation.rigs.v1", rigs);
      if (!models) return;
      if (target==="profile") {
        customer.models = models;
        save("automation.customer.v1",customer);
      } else {
        scope = models;
        const session = activeSession();
        if (session) {
          if (session.incident && JSON.stringify(session.models)!==JSON.stringify(models)) {
            session.incident = null;
            session.historyStart = session.messages.length;
          }
          session.models = models;
          save("automation.sessions.v1",sessions);
        }
      }
      render();
    });
    $("#status").innerHTML = "<i></i> 本地服务已连接";
    if (role==="customer") {
      scope = [...customer.models];
      if (!read("automation.onboarded",false)) wizard = 0;
    }
    render();
    loadOpsData();
  } catch {
    $("#status").classList.add("down");
    $("#status").innerHTML = "<i></i> 服务未连接";
    root.innerHTML = '<p class="loading">本地服务暂未连接，请启动服务后刷新页面。</p>';
  }
}

startup();
