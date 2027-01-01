export function escapeHTML(value) {
  const entities = {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"};
  return String(value == null ? "" : value).replace(/[&<>"']/g,char=>entities[char]);
}

function inline(value) {
  return escapeHTML(value)
    .replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>")
    .replace(/`([^`]+)`/g,"<code>$1</code>")
    .replace(/!\[(F\d+)\]\([^)]*\)|【(F\d+)】/g,(_,imageRef,textRef)=>`[${imageRef || textRef}]`)
    .replace(/\[([SLF]\d+)\]/g,'<button class="reference" data-ref="$1">[$1]</button>');
}

function protectMath(value, formulas) {
  return value.split(/(^```[^\n]*\n[\s\S]*?(?:\n```[^\n]*|$)|`[^`\n]+`)/m)
    .map((part, index) => index%2 ? part : part.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([^\n]+?)\\\)|(?:^|[^\\$])\$([^$\n]+?)\$/g,
      (match, block, square, paren, inlineMath) => {
        const formula = block || square || paren || inlineMath;
        if (!window.katex || formula.length > 2500) return match;
        const displayMode = Boolean(block || square);
        try {
          const rendered = window.katex.renderToString(formula.trim(), {
            displayMode, throwOnError:true, trust:false, strict:"ignore", maxExpand:500, maxSize:30,
          });
          const marker = `\uE000${formulas.push(rendered)-1}\uE001`;
          return inlineMath && match[0]!=="$" ? match[0] + marker : marker;
        } catch {
          return match;
        }
      })).join("");
}

export function markdown(value) {
  const out = [];
  const formulas = [];
  let list = "", code = false, table = false;
  const lines = protectMath(value,formulas).split("\n");
  const closeList = () => {if (list) {out.push(`</${list}>`); list="";}};
  const closeTable = () => {if(table){out.push("</tbody></table></div>"); table=false;}};
  const cells = line => line.trim().replace(/^\||\|$/g,"").split("|").map(cell=>cell.trim());
  for (let i=0;i<lines.length;i++) {
    const line = lines[i];
    if (/^```/.test(line)) {
      closeList();
      closeTable();
      out.push(code ? "</pre>" : "<pre>");
      code = !code;
      continue;
    }
    if (code) {out.push(escapeHTML(line)+"\n"); continue;}
    if (table && /^\s*\|.*\|\s*$/.test(line)) {
      out.push("<tr>"+cells(line).map(cell=>"<td>"+inline(cell)+"</td>").join("")+"</tr>");
      continue;
    }
    closeTable();
    if (/^\s*\|.*\|\s*$/.test(line) && /^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$/.test(lines[i+1] || "")) {
      closeList();
      out.push('<div class="answer-table"><table><thead><tr>'+cells(line).map(cell=>"<th>"+inline(cell)+"</th>").join("")+"</tr></thead><tbody>");
      table = true;
      i++;
      continue;
    }
    const match = line.match(/^(?:([-+*])|(\d+)\.)\s+(.+)$/);
    if (match) {
      const kind = match[1]?"ul":"ol";
      if (list!==kind) {closeList();list=kind;out.push(`<${list}>`);}
      out.push(`<li>${inline(match[3])}</li>`);
      continue;
    }
    closeList();
    if (!line.trim()) continue;
    if (/^#{1,6}\s/.test(line)) out.push(`<h3>${inline(line.replace(/^#+\s*/,""))}</h3>`);
    else if (/^>\s*/.test(line)) out.push(`<blockquote>${inline(line.replace(/^>\s*/,""))}</blockquote>`);
    else out.push(`<p>${inline(line)}</p>`);
  }
  closeList();
  closeTable();
  if (code) out.push("</pre>");
  return out.join("").replace(/\uE000(\d+)\uE001/g,(marker,index)=>formulas[index] || marker);
}

const sourceName = {official:"汇川官网",local:"本地经验",learning:"学习笔记",textbook:"中文教材",web:"联网结果",knowledge:"工程师问答库"};

export function figureCards(items) {
  return (items || []).map(item => {
    if (!/^\/api\/figures\/[a-f0-9]{20}\.png$/.test(item.image_url)) return "";
    const target = item.download || item.url;
    const figureLink = /^https:\/\//.test(target || "") ?
      `<a href="${escapeHTML(target.replace(/#.*$/,""))}#page=${Number(item.page)}" target="_blank" rel="noopener">官网下载 PDF ↗</a>` : "";
    return `<figure class="manual-figure" data-figure="${escapeHTML(item.ref || "")}">
      <a href="${escapeHTML(item.image_url)}" target="_blank" rel="noopener" aria-label="打开配图原尺寸">
        <img loading="lazy" src="${escapeHTML(item.image_url)}" alt="${escapeHTML(item.caption)}">
      </a><figcaption><strong>${item.ref?`[${escapeHTML(item.ref)}] `:""}${escapeHTML(item.caption)}</strong>
      <span>${escapeHTML(item.title)} · PDF 第 ${Number(item.page)} 页 ${figureLink}</span></figcaption></figure>`;
  }).join("");
}
function evidence(source, showPreview=true) {
  const {title,page,source:kind,content,url,section,ref} = source;
  const link = /^https:\/\//.test(url||"") ?
    `<p><a href="${escapeHTML(url)}" target="_blank" rel="noopener noreferrer">查看来源 ↗</a></p>` : "";
  const download = /^https:\/\//.test(source.download||"") ?
    `<p><a href="${escapeHTML(source.download)}" target="_blank" rel="noopener noreferrer">官网下载 PDF ↗</a></p>` : "";
  return `<details class="evidence"><summary><span class="source-tag">${ref?escapeHTML(ref)+" · ":""}${sourceName[kind]||"资料"}</span>
  <strong>${escapeHTML(title)}</strong>${page?` · 第 ${page} 页`:""}</summary>${section?`<p>${escapeHTML(section)}</p>`:""}
  ${showPreview&&content?`<pre>${escapeHTML(content)}</pre>`:""}${download || link}</details>`;
}

function ranks(items) {
  return items.length ? items.map(item =>
    `<p>${escapeHTML(item.title)}${item.page?` · P${item.page}`:""} · ${item.score}</p>`
  ).join("") : "<p>没有匹配结果</p>";
}

export function ledgerBar(ledger, compact=false) {
  const segs = (ledger.breakdown || []).filter(block => block.tokens > 0)
    .map(block => `<span class="seg seg-${block.key}" style="flex:${block.tokens}" title="${escapeHTML(block.label)} · ${block.tokens} tokens"></span>`).join("");
  if (compact) {
    return `<div class="stack-bar" aria-label="上下文组成">${segs}</div>
      <div class="mini-legend">${(ledger.breakdown || []).filter(block => block.tokens > 0).map(block =>
        `<span><i class="seg-dot seg-${block.key}"></i>${escapeHTML(block.label.split("（")[0])} ${block.tokens}</span>`).join("")}</div>`;
  }
  return `<div class="stack-bar" aria-label="上下文组成">${segs}</div>`;
}

export function traceCard(item) {
  let body = "";
  switch(item.stage) {
    case "incident":
      body = item.snapshot ? `<pre>${escapeHTML(JSON.stringify(item.snapshot,null,2))}</pre>` : "<p>本轮未沿用旧记录</p>";
      break;
    case "intent":
      body = `<p>型号 · ${escapeHTML(item.models.join("、") || "待确认")}</p><p>报警码 · ${escapeHTML(item.alarms.join("、") || "待确认")}</p>
        <p>查证主题 · ${escapeHTML(item.subjects.join("、") || "故障现象")}</p><p>${escapeHTML(item.operator_hypothesis)}</p>`;
      break;
    case "action":
      body = `<p>${item.native?"原生 Function Calling":"本地查证策略"} · ${escapeHTML(item.tool)}</p><pre>${escapeHTML(JSON.stringify(item.args,null,2))}</pre>`;
      break;
    case "observation":
      body = `<p>${item.count} 段相关证据 · ${item.exact_count} 段同型号手册</p>
        ${item.error?`<p>${escapeHTML(item.error)}</p>`:""}${item.hits.map(hit=>`<p>${escapeHTML(hit.title)}${hit.page?` · P${hit.page}`:""} · ${escapeHTML(hit.topics.join("、"))}</p>`).join("")}
        ${item.recall&&item.recall.keyword?`<details class="evidence"><summary>BM25 / 向量候选</summary><strong>BM25</strong>${ranks(item.recall.keyword)}
        <strong>向量</strong>${ranks(item.recall.semantic)}</details>`:""}`;
      break;
    case "query":
      body = `<p>设备范围 · ${escapeHTML(item.device)}</p><pre>${escapeHTML(item.query)}</pre>`;
      break;
    case "recall":
      body = `<p>${item.eligible} 个候选切片</p><strong>BM25</strong>${ranks(item.keyword)}
      <strong>向量余弦相似度</strong>${item.semantic_enabled?ranks(item.semantic):"<p>本次未使用向量</p>"}
      ${item.config?`<p>${escapeHTML(item.config.strategy)} · ${escapeHTML(item.config.embedding)} · ${item.retrieval_ms} ms</p>`:""}
      ${item.rerank&&item.rerank.length?"<strong>Cross-Encoder 精排</strong>"+ranks(item.rerank):""}`;
      break;
    case "knowledge":
    case "rerank":
      body = item.candidates.map(source=>evidence(source)).join("") || "<p>无可用切片</p>";
      break;
    case "figures":
      body = figureCards(item.figures);
      break;
    case "context":
      body = `<p>${item.local_count?`${item.local_count} 段本地资料仅用于面板查看。`:"以下为模型使用的资料。"}</p>
      ${item.sources.map(source=>evidence(source)).join("")}<details class="evidence"><summary>查看完整证据文本</summary>
      <pre>${escapeHTML(item.context || "没有公开证据")}</pre></details>`;
      break;
    case "tool":
      body = item.result?`<pre>${escapeHTML(JSON.stringify({tool:item.tool,args:item.args,result:item.result},null,2))}</pre>`:"";
      break;
    case "web":
      body = (item.results && item.results.map(source=>evidence(source)).join("")) || "<p>暂无联网证据</p>";
      break;
    case "skill": {
      const matched = item.matched || [];
      const tools = item.tools || [];
      body = `<p>常驻索引 ${Number(item.index_chars || 0)} 字符${matched.length
        ? ` → 命中 <strong>${escapeHTML(matched.join("、"))}</strong> → 注入正文 ${Number(item.body_chars || 0)} 字符`
        : " · 本轮未命中（不加载正文）"}</p>`
        + (tools.length ? `<p>Agent 可调用工具：<strong>${escapeHTML(tools.join("、"))}</strong>（由模型在对话中决定调用顺序）</p>` : "")
        + (item.competitor_brief_chars ? `<p>竞品库摘要 ${Number(item.competitor_brief_chars)} 字符</p>` : "")
        + (item.skills_body === false ? "<p>正文开关已关闭：仅常驻索引</p>" : "");
      break;
    }
    case "generate":
      body = `<p>${item.rounds ? `共 ${item.rounds} 轮决策 · ` : ""}${item.tool_calls !== undefined ? `调用工具 ${Number(item.tool_calls)} 次 · ` : ""}${item.round ? `第 ${item.round} 轮 · ` : ""}模型 ${escapeHTML(item.model || "")}</p>`;
      break;
    case "tool_call": {
      const result = item.result;
      body = `<p>工具 <strong>${escapeHTML(item.tool || "")}</strong>${item.call_index ? ` · 第 ${Number(item.call_index)} 次调用` : ""}${item.round ? ` · 第 ${Number(item.round)} 轮` : ""}</p>
        <pre>${escapeHTML(JSON.stringify(item.args || {}, null, 2))}</pre>`
        + (result
          ? `<p class="stage-status${result.ok === false ? " failed" : ""}">${result.ok === false ? "失败" : "已完成"} · ${Number(result.duration_ms || 0)} ms</p>`
          : `<p class="stage-status">执行中…</p>`);
      break;
    }
    case "tool_result":
      body = `<p>${item.ok === false ? "<strong>失败</strong>" : "成功"} · 返回 ${Number(item.result_chars || 0)} 字符 · ${Number(item.duration_ms ?? item.ms ?? 0)} ms</p>
        ${item.summary ? `<p>${escapeHTML(item.summary)}</p>` : ""}
        <details><summary>查看返回预览</summary><pre>${escapeHTML(item.preview || "")}</pre></details>`;
      if (item.subagent) {
        const calls = item.subagent.tool_calls || [];
        body += `<p>子代理决策 ${Number(item.subagent.rounds)} 轮 · 工具调用 ${calls.length} 次</p>`;
        for (const call of calls) {
          body += `<details><summary>第 ${Number(call.round)} 轮 · ${escapeHTML(call.name)} · ${call.ok ? "成功" : "失败"} · ${Number(call.duration_ms)} ms</summary>
            <pre>${escapeHTML(JSON.stringify(call.arguments, null, 2))}</pre><p>${escapeHTML(call.summary || "")}</p></details>`;
        }
      }
      break;
    case "ledger": {
      const rows = (item.breakdown || []).filter(block => block.tokens > 0).map(block =>
        `<p><i class="seg-dot seg-${block.key}"></i>${escapeHTML(block.label)} · ${Number(block.tokens)} tokens（${Number(block.chars)} 字符）</p>`).join("");
      body = `<p><strong>${Number(item.total || 0)}</strong> tokens（估算）· 占 ${Math.round(Number(item.budget || 64000) / 1000)}k 预算 ${Number(item.percent || 0)}%</p>
        ${ledgerBar(item)}
        <details><summary>分段明细</summary>${rows}</details>
        <p>${escapeHTML(item.estimator || "")}</p>`;
      break;
    }
  }
  if (item.status) body += `<p class="stage-status">${escapeHTML(item.status)}</p>`;
  return `<details class="trace-item" data-stage="${item.stage}"${item.call_id ? ` data-call="${escapeHTML(item.call_id)}"` : ""} ${["query","recall","generate","tool_call","tool_result"].includes(item.stage)?"open":""}>
    <summary>${escapeHTML(item.title)} <span class="ms">${item.ms} ms</span></summary><div class="trace-body">${body}</div></details>`;
}

export function exportMarkdown(title, answer) {
  const context = answer.events.find(item=>item.stage==="context");
  const sources = context ? context.sources : [];
  const illustrations = context ? (context.figures || []) : [];
  const refs = sources.filter(source=>answer.text.includes(`[${source.ref}]`)).map(source =>
    `- [${source.ref}] ${source.title}${source.page?` · 第 ${source.page} 页`:""}${source.url?` · ${source.url}`:""}`
  );
  const graphics = illustrations.map(item=>`![${item.caption}](${location.origin}${item.image_url})\n\n${item.title} · PDF 第 ${item.page} 页`).join("\n\n");
  const text = "# " + title + "\n\n" + answer.text + (graphics?"\n\n## 手册配图\n\n"+graphics:"") +
    (refs.length?"\n\n## 引用资料\n\n"+refs.join("\n"):"")+"\n";
  const filename = title.replace(/[<>:"/\\|?*\x00-\x1f]/g,"_")+".md";
  if (window.AutomationAndroid) {
    window.AutomationAndroid.saveMarkdown(filename,text);
    return;
  }
  const url = URL.createObjectURL(new Blob([text],{type:"text/markdown;charset=utf-8"}));
  const link = document.createElement("a");
  link.download = filename;
  link.href = url;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
