import {escapeHTML as e, markdown, traceCard} from "./render.js";

const $ = selector => document.querySelector(selector);
const labels = {
  hit5: "手册页 Hit@5", rr: "手册页 MRR", tool_choice: "工具编排通过率", parameters: "关键参数通过率",
  efficiency: "轨迹效率", redundancy: "重复调用率", recovery: "故障恢复率", citation_validity: "引用编号有效率",
  latency_ms: "平均耗时", faithfulness: "事实有据率 · 模型判分", refusal: "拒答率 · 模型判分",
  evidence_precision: "标注页排序精度", evidence_recall: "证据要点覆盖率",
  answer_relevance:"回答相关性 · 模型判分", basic:"基础分 · L1/L2", reliability:"可靠分 · L3/L4",
};
const levels = {"1":"L1 参数与证据", "2":"L2 多轮编排", "3":"L3 失败恢复", "4":"L4 安全边界"};
const attribution = {A:"有证据且答对",B:"有证据但答错",C:"缺证据但答对",D:"缺证据且答错"};
let history = [];

function score(key,value) {
  if (value === null || value === undefined) return "—";
  if (key === "latency_ms") return (value/1000).toFixed(1)+" s";
  if (key === "rr") return Number(value).toFixed(2);
  return Math.round(value*100)+"%";
}

function detail(row) {
  const state = row.pass === true ? "通过" : row.pass === false ? "未通过" : "未测";
  return `<details class="eval-case"><summary><span class="eval-id">${e(row.id)}</span><strong>${e(row.question)}</strong>
     <span class="eval-state ${row.pass===true?"ok":row.pass===false?"fail":""}">${state}</span></summary>
    <div class="eval-case-body"><p>${e(row.criteria)}</p>
    <p>${row.calls} 次真实工具执行 · ${row.native_calls} 次原生函数调用${row.attribution?" · "+attribution[row.attribution]:""}</p>
    ${row.pages?`<p>标注手册页 ${row.pages.join("、")}${row.second_pages?" · 第二组 "+row.second_pages.join("、"):""}</p>`:""}
    ${row.judge ? `<p>模型判分 · ${e(row.judge.note)}</p>` : row.judge_error ? `<p>裁判调用异常 · ${e(row.judge_error)}</p>` : ""}
    ${row.trace.map(traceCard).join("")}
    ${traceCard({stage:"context",title:"评测证据",ms:row.latency_ms,local_count:0,sources:row.sources,
      context:row.sources.map(item=>`[${item.ref}] ${item.title}\n${item.content}`).join("\n\n")})}
    ${row.answer?`<div class="markdown">${markdown(row.answer)}</div>`:""}
    </div></details>`;
}

function render() {
  const report = history[Number($("#eval-history").value)||0];
  const panel = $("#eval-report");
  if (!report) {
    panel.innerHTML = '<div class="catalog-empty">暂无评测记录。运行一次评测即可生成报告。</div>';
    return;
  }
  panel.innerHTML = `<p class="eval-meta">${report.results.length} 条固定用例 · ${report.index_chunks} 个索引切片 · ${report.generation?"端到端":"检索与轨迹"}评测</p>
    <div class="eval-grid">${Object.entries(report.metrics).map(([key,value])=>`<div><span>${labels[key]}</span><strong>${score(key,value)}</strong></div>`).join("")}</div>
    <div class="eval-levels">${Object.entries(report.levels).map(([key,row])=>`<div><span>${levels[key]}</span><strong>${row.measured?row.passed+" / "+row.measured:"未测"}</strong></div>`).join("")}</div>
    ${report.generation?`<div class="eval-attribution">${Object.entries(attribution).map(([key,label])=>`<span>${label} <b>${report.attribution[key]||0}</b></span>`).join("")}</div>`:""}
    <h2>逐题轨迹</h2>${report.results.map(detail).join("")}`;
}

async function load() {
  const response = await fetch("/api/eval",{cache:"no-store"});
  if (!response.ok) throw new Error("读取评测报告失败");
  history = await response.json();
  $("#history-label").hidden = !history.length;
  $("#eval-history").innerHTML = history.map((item,index)=>`<option value="${index}">${e(new Date(item.time).toLocaleString())} · ${item.generation?"端到端":"检索与轨迹"}</option>`).join("");
  render();
}

async function run(generation) {
  const buttons = document.querySelectorAll(".eval-actions button");
  buttons.forEach(button=>{button.disabled = true;});
  $("#eval-status").textContent = "正在运行固定题集。可继续查看上一轮报告。";
  try {
    const response = await fetch("/api/eval?generation="+generation,{method:"POST",headers:{"X-Workbench-Request":"1"}});
    if (!response.ok) throw new Error("评测请求失败 · HTTP "+response.status);
    await load();
    $("#eval-status").textContent = "评测已保存";
  } catch (error) {
    $("#eval-status").textContent = error.message;
  } finally {
    buttons.forEach(button=>{button.disabled = false;});
  }
}

$("#retrieval-run").onclick = () => run(false);
$("#full-run").onclick = () => run(true);
$("#eval-history").onchange = render;
load().catch(error=>{$("#eval-status").textContent=error.message;});
