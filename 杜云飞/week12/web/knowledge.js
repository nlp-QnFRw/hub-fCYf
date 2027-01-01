import {escapeHTML as e} from "./render.js";

export function knowledgePage() {
  return `<section class="stage-page"><h2>应用工程师问答库</h2><p>录入后即可召回。完全匹配的问题直接返回已录入的答案。</p>
  <form id="knowledge-form" class="form-grid">
    <input type="hidden" name="id" value="">
    <label class="full">问题<input name="question" type="text" minlength="3" maxlength="260" required></label>
    <label class="full">答案<textarea name="answer" minlength="3" maxlength="4500" rows="5" required></textarea></label>
    <label>关联设备型号<input name="model" type="text" maxlength="72" placeholder="可选"></label>
    <label class="dev-check"><input type="checkbox" name="available_to_customers">允许客户和售前问答引用</label>
    <div class="full dev-buttons"><button class="primary">保存问答</button><button type="reset" class="secondary">清空</button></div>
  </form><p id="knowledge-state" role="status"></p>
  <label class="dev-library-search">搜索问答<input id="knowledge-search" type="text" placeholder="按问题、答案或型号"></label>
  <div id="knowledge-list"></div></section>`;
}

let items=[];
async function request(path,method="GET",body) {
  const reply=await fetch(path,{method,headers:{"X-Workbench-Role":"engineer","Content-Type":"application/json",
    "X-Workbench-Request":"1"},body:body===undefined ? undefined : JSON.stringify(body)});
  const data=await reply.json();
  if (!reply.ok) throw new Error(typeof data.detail==="string" ? data.detail : "请检查问题和答案长度");
  return data;
}

function list() {
  const panel=document.querySelector("#knowledge-list");
  if (!panel) return;
  const search=document.querySelector("#knowledge-search").value.toLowerCase();
  panel.innerHTML=items.filter(item=>[item.question,item.answer,item.model].join(" ").toLowerCase().includes(search))
    .map(item=>`<details class="eval-case"><summary><strong>${e(item.question)}</strong><small>${e(item.model || "通用")}</small></summary>
      <div class="eval-case-body"><pre class="dev-text">${e(item.answer)}</pre>
      <p>${item.available_to_customers?"客户和售前可引用":"仅应用工程师"}</p><div class="dev-buttons">
      <button type="button" class="secondary" data-qa-edit="${item.id}">编辑</button>
      <button type="button" class="quiet" data-qa-delete="${item.id}">删除</button></div></div></details>`).join("") ||
      "<p class='catalog-empty'>没有匹配的问答。</p>";
}

export async function bindKnowledge() {
  const form=document.querySelector("#knowledge-form");
  if (!form) return;
  const status=document.querySelector("#knowledge-state");
  const refresh=async()=>{items=await request("/api/knowledge");list();};
  const reset=()=>{form.reset();form.elements.id.value="";};
  form.onreset=()=>{form.elements.id.value="";};
  form.onsubmit=async event=>{
    event.preventDefault();
    const fields=form.elements;
    const button=form.querySelector("button.primary");
    button.disabled=true;
    try {
      await request("/api/knowledge"+(fields.id.value?"?identity="+fields.id.value:""),"POST",{
        question:fields.question.value,answer:fields.answer.value,model:fields.model.value,
        available_to_customers:fields.available_to_customers.checked,
      });
      reset();await refresh();status.textContent="已保存，立即可检索。";
    } catch(error){status.textContent=error.message;}
    finally{button.disabled=false;}
  };
  document.querySelector("#knowledge-search").oninput=list;
  document.querySelector("#knowledge-list").onclick=async event=>{
    const button=event.target.closest("[data-qa-edit],[data-qa-delete]");
    if (!button) return;
    const item=items.find(entry=>entry.id===Number(button.dataset.qaEdit||button.dataset.qaDelete));
    if (!item) return;
    if (button.dataset.qaEdit) {
      form.elements.id.value=item.id;
      for (const key of ["question","answer","model"]) form.elements[key].value=item[key];
      form.elements.available_to_customers.checked=Boolean(item.available_to_customers);
      form.elements.question.focus();
    } else if (window.confirm("删除这条问答？")) {
      try{await request(`/api/knowledge/${item.id}/delete`,"POST");await refresh();status.textContent="已删除。";}
      catch(error){status.textContent=error.message;}
    }
  };
  try{await refresh();}catch(error){status.textContent=error.message;}
}
