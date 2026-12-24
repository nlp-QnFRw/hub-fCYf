import {escapeHTML as e, figureCards} from "./render.js";

const $ = selector => document.querySelector(selector);
let options, selected, offset = 0, page = "", searchTimer, detailVersion = 0;
const strategies = {bm25:"BM25",vector:"Bi-Encoder",hybrid:"混合 RRF"};
const encoders = {bge:"BGE-small-zh",minilm:"MiniLM 多语",qwen:"Qwen3 0.6B INT8"};

async function api(url, body) {
  const reply = await fetch(url,body===undefined ? {cache:"no-store"} :
    {method:"POST",headers:{"Content-Type":"application/json","X-Workbench-Request":"1"},body:JSON.stringify(body)});
  const data = await reply.json();
  if (!reply.ok) throw new Error(typeof data.detail==="string" ? data.detail : "请求失败");
  return data;
}

function choices() {
  const form = $("#retrieval-options").elements;
  return {strategy:form.strategy.value,embedding:form.embedding.value,rerank:form.rerank.checked};
}

function settings(data) {
  options = data;
  const form = $("#retrieval-options").elements;
  form.embedding.innerHTML = data.embeddings.map(model=>
    `<option value="${model.id}" ${model.weights?"":"disabled"}>${encoders[model.id]}${model.indexed?"":model.weights?" · 待建索引":" · 权重未就绪"}</option>`).join("");
  form.strategy.value = data.settings.strategy;
  form.embedding.value = data.settings.embedding;
  form.rerank.checked = data.settings.rerank;
  form.rerank.disabled = !data.reranker.ready;
  $("#search-state").textContent = data.reranker.ready ? "精排模型 · "+data.reranker.name : "精排模型权重尚未就绪";
}

function bench(report) {
  if (!report) return;
  $("#benchmark").innerHTML = `<h2>检索对照结果</h2><p>${report.cases} 条固定题 · ${report.chunks} 个切片 · ${e(new Date(report.time*1000).toLocaleString())}${report.reranker?" · "+e(report.reranker):""}</p>
  <div class="answer-table"><table><thead><tr><th>首阶段</th><th>Embedding</th><th>精排</th><th>Hit@5</th><th>MRR@5</th><th>P50</th><th>P95</th></tr></thead><tbody>
  ${report.results.map(row=>`<tr><td>${strategies[row.config.strategy]}</td><td>${row.config.strategy==="bm25"?"—":encoders[row.config.embedding]}</td>
    <td>${row.config.rerank?"开启":"关闭"}</td><td>${Math.round(row.hit5*100)}%</td><td>${row.mrr.toFixed(3)}</td><td>${row.p50_ms} ms</td><td>${row.p95_ms} ms</td></tr>`).join("")}</tbody></table></div>
  ${report.results.map(row=>`<details class="eval-case"><summary>${strategies[row.config.strategy]} ${row.config.strategy==="bm25"?"":encoders[row.config.embedding]} ${row.config.rerank?"+ 精排":""}</summary>
  <div class="eval-case-body">${row.cases.map(item=>`<p><b>${e(item.query)}</b> · ${item.rank?"命中第 "+item.rank+" 位":"未命中"} · ${item.ms} ms
  <br>标注页 ${item.pages.join("、")} · ${e(item.gold)}<br>${item.top.map(hit=>e(hit.title)+" P"+hit.page).join(" / ")}</p>`).join("")}</div></details>`).join("")}`;
}

async function library() {
  const data = await api("/api/dev/library?q="+encodeURIComponent($("#doc-search").value));
  $("#coverage").textContent = Object.entries(data.queue).map(([status,n])=>status+" "+n).join(" · ");
  $("#docs").innerHTML = `<small>${data.documents.length} 份原件</small>`+data.documents.map(item=>
    `<button type="button" data-file="${e(item.filename)}" class="dev-doc"><strong>${e(item.title)}</strong><small>${item.chunks} 段文本 · ${item.figures} 张图${!item.chunks&&!item.figures?" · 仅有原件":""}</small></button>`).join("");
}

async function viewDocument() {
  const version = ++detailVersion;
  const key = encodeURIComponent(selected);
  const data = await api(`/api/dev/document/${key}?offset=${offset}${page?"&page="+page:""}`);
  if (version!==detailVersion) return;
  $("#doc-detail").innerHTML = `<h2>${e(data.title)}</h2><p>${e(selected)}</p>
  <div class="dev-buttons"><a class="secondary" target="_blank" rel="noopener" href="/api/dev/original/${key}${page?"#page="+page:""}">打开本地 PDF 原件 ↗</a>
  ${data.download?`<a class="secondary" target="_blank" rel="noopener" href="${e(data.download)}">官网下载 PDF ↗</a>`:""}</div>
  <form id="page-filter"><label>按 PDF 页筛选 <input name="page" type="number" min="1" value="${e(page)}" placeholder="全部"></label><button class="secondary">筛选</button></form>
  <h3>解析片段 · ${data.total}</h3>${data.chunks.map(item=>`<details class="eval-case"><summary>PDF 第 ${item.page} 页 · ${e(item.section)}</summary><pre class="dev-text">${e(item.content)}</pre></details>`).join("") || "<p>当前分页没有文本切片。</p>"}
  <div class="dev-buttons">${offset?`<button class="secondary" data-offset="${Math.max(0,offset-20)}">上一批</button>`:""}${offset+20<data.total?`<button class="secondary" data-offset="${offset+20}">下一批</button>`:""}</div>
  <h3>已解析配图</h3>${figureCards(data.figures) || "<p>当前分页没有配图。</p>"}`;
}

const showError = error => {$("#search-state").textContent=error.message;};
document.querySelectorAll("[data-tab]").forEach(button=>button.onclick=()=>{
  $("#search").hidden=button.dataset.tab!=="search";
  $("#library").hidden=button.dataset.tab!=="library";
  if (!$("#library").hidden) library().catch(showError);
});
$("#doc-search").oninput=()=>{clearTimeout(searchTimer); searchTimer=setTimeout(()=>library().catch(showError),180);};
$("#docs").onclick=event=>{
  const item=event.target.closest("[data-file]");
  if (!item) return;
  selected=item.dataset.file; offset=0; page="";
  viewDocument().catch(showError);
};
$("#doc-detail").onclick=event=>{
  const item=event.target.closest("[data-offset]");
  if (item) {offset=Number(item.dataset.offset); viewDocument().catch(showError);}
};
$("#doc-detail").onsubmit=event=>{
  event.preventDefault(); page=event.target.elements.page.value; offset=0; viewDocument().catch(showError);
};
$("#retrieval-options").onsubmit=async event=>{
  event.preventDefault();
  try {settings(await api("/api/dev/settings",choices())); $("#search-state").textContent="已更新新对话的检索策略";}
  catch(error){showError(error);}
};
$("#run-benchmark").onclick=async event=>{
  const control=event.currentTarget;
  control.disabled=true;
  $("#search-state").textContent="正在对照运行各检索策略，精排可能需要较长时间。";
  try {bench(await api("/api/dev/benchmark",choices())); $("#search-state").textContent="实测已保存";}
  catch(error){showError(error);}
  finally{control.disabled=false;}
};
$("#build-embedding").onclick=async event=>{
  const control=event.currentTarget;
  const model=choices().embedding;
  control.disabled=true;
  try {
    const job=await api("/api/dev/embedding/"+model,{});
    $("#search-state").textContent=job.status;
    if(job.status==="构建中"){
      const timer=setInterval(async()=>{
        try{
          const data=await api("/api/dev/settings");
          const state=data.jobs[model];
          $("#search-state").textContent=state;
          if(state!=="构建中"){
            clearInterval(timer);settings(data);
            $("#retrieval-options").elements.embedding.value=model;
            $("#search-state").textContent=state;control.disabled=false;
          }
        }catch(error){clearInterval(timer);showError(error);control.disabled=false;}
      },1800);
      return;
    }
  } catch(error){showError(error);}
  control.disabled=false;
};
api("/api/dev/settings").then(settings).catch(showError);
api("/api/dev/benchmark").then(history=>bench(history[0])).catch(showError);
