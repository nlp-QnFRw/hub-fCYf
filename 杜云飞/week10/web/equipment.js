import {escapeHTML as e, figureCards} from "./render.js";

const matches = (text, query) => text.toLowerCase().includes(query.trim().toLowerCase());
export const partKey = part => JSON.stringify([part.series, part.model]);
const groupGlyph = {servo:"⌁",inverter:"∿",plc:"▥",hmi:"▣",io:"▤"};
const industryThemes = [
  ["包装|印刷|纸", "▧", "包装与印刷"], ["织|丝|棉|布", "⌗", "纺织与材料"],
  ["木工|玻璃|机床|金属|陶瓷", "◇", "加工与制造"], ["光伏|锂电", "ϟ", "新能源制造"],
  ["手机", "▯", "精密制造"], ["塑|压", "◫", "工业设备"],
];

export function industryPicker(items, query, selected) {
  const choice = items.filter(name => matches(name, query));
  return choice.map(name => {
    const theme = industryThemes.find(item => new RegExp(item[0]).test(name)) || ["","▦","通用自动化"];
    return `<button type="button" class="industry-card ${selected===name?"picked":""}" data-industry="${e(name)}" aria-pressed="${selected===name}">
      <span class="industry-icon" aria-hidden="true">${theme[1]}</span><strong>${e(name)}</strong><small>${theme[2]}</small></button>`;
  }).join("") + (query.trim() && !items.includes(query.trim()) ?
    `<button type="button" class="industry-card custom-card" data-industry="${e(query.trim())}"><span class="industry-icon">＋</span><strong>使用「${e(query.trim())}」</strong><small>自定义行业</small></button>` : "");
}

function productPhoto(product, mode) {
  if (product.image) return `<img class="product-photo" src="/media/${e(product.image)}" alt="" loading="lazy">`;
  return `<span class="product-glyph" aria-hidden="true">${mode==="model"?"▥":(groupGlyph[product.device] || "◇")}</span>`;
}

export class Equipment {
  constructor(host, meta, onConfirm) {
    this.host = host;
    this.meta = meta;
    this.byId = new Map(meta.products.map(item => [item.id,item]));
    this.onConfirm = onConfirm;
    host.addEventListener("click",event => this.click(event));
    host.addEventListener("input",event => this.input(event));
    host.addEventListener("submit",event => this.submit(event));
    host.addEventListener("dragstart",event => this.dragStart(event));
    host.addEventListener("dragover",event => this.dragOver(event));
    host.addEventListener("drop",event => this.drop(event));
    host.addEventListener("dragend",() => this.cleanDrag());
    host.addEventListener("pointerdown",event => this.touchStart(event));
    host.addEventListener("pointermove",event => this.touchMove(event));
    host.addEventListener("pointerup",event => this.touchEnd(event));
    host.addEventListener("pointercancel",() => this.clearTouch());
    host.addEventListener("close",() => {this.cleanDrag(); this.clearTouch();});
  }

  start(target, selection, rigs) {
    this.target = target;
    this.selected = [...selection];
    this.rigs = rigs;
    this.rigDraft = null;
    this.view = "catalog";
    this.group = "";
    this.series = "";
    this.query = "";
    this.limit = 36;
    this.manuals = new Map();
    this.preview = "";
    this.render();
    this.host.showModal();
  }

  title(part) {
    const item = this.byId.get(part.series);
    return part.model || (item ? item.code : part.series);
  }

  badge(part) {
    const product = this.byId.get(part.series);
    return `<span class="part-tag" title="${e(product ? product.title : "")}">${e(this.title(part))}</span>`;
  }

  render() {
    const scroll = this.host.querySelector(".library-scroll");
    const offset = scroll ? scroll.scrollTop : 0;
    this.host.innerHTML = `<header class="equipment-head"><div class="equipment-heading"><span>汇川产品目录</span><h2 id="equipment-title">${this.rigDraft?"搭建设备组合":"选择设备"}</h2></div>
      <button class="icon equipment-close" data-equip="close" aria-label="关闭设备选择">×</button></header>
      <div class="equipment-tabs"><button data-equip="catalog" class="${this.view==="catalog"?"active":""}">产品目录</button>
      <button data-equip="rigs" class="${this.view==="rigs"?"active":""}">我的设备组合</button>
      <button data-equip="new-rig" class="secondary">＋ 搭建设备组合</button></div>
      ${this.view==="catalog" ? this.catalog() : this.rigList()}
      <footer class="equipment-footer">
        <div class="equipment-selected"><strong>已选 ${this.selected.length} 个型号</strong><div>${this.selected.map(part => `<button class="part-tag" data-equip="unselect" data-key="${e(partKey(part))}" aria-label="移除 ${e(part.model)}">${e(part.model)} ×</button>`).join("")}</div></div>
        <button class="quiet" data-equip="clear">清空选择</button><button class="primary" data-equip="confirm">应用选择</button>
      </footer>`;
    const next = this.host.querySelector(".library-scroll");
    if (next) next.scrollTop = offset;
  }

  catalog() {
    const item = this.byId.get(this.series);
    const groups = [...new Set(this.meta.products.map(product=>product.group))];
    return `<div class="equipment-layout ${this.rigDraft?"with-builder":""}">
      <section class="library">
        <div class="library-tools">
          ${item ? `<button class="quiet go-back" data-equip="back">‹ 全部产品系列</button><div class="series-heading"><h3>${e(item.code)}</h3><span>${e(item.title)}</span></div>` : ""}
          <input id="equipment-search" type="text" aria-label="${item?"搜索型号":"搜索产品系列"}" placeholder="${item?"搜索型号，或在下方输入铭牌型号":"搜索名称、系列或型号"}" value="${e(this.query)}">
          ${item ? `<a class="source-link" href="${e(item.url)}" target="_blank" rel="noopener noreferrer">汇川官网 ↗</a>
          ${!this.rigDraft?`<button class="quiet manual-toggle" data-equip="manual" data-model="${e(item.code)}">查看型号与铭牌图</button>`:""}` : `<nav class="catalog-filters" aria-label="产品分类">
          ${["",...groups].map(group=>`<button type="button" class="${group===this.group?"active":""}" data-equip="filter" data-group="${e(group)}">${e(group || "全部产品")}</button>`).join("")}</nav>`}
        </div>
        <div class="library-scroll"><div class="library-list">${this.cards()}</div></div>
      </section>
      ${this.rigDraft ? this.builder() : ""}
    </div>`;
  }

  cards() {
    const product = this.byId.get(this.series);
    if (product) {
      const found = product.models.filter(model=>matches(model.code,this.query));
      const preview = this.preview ? this.manuals.get(this.preview) : null;
      return `${this.preview?`<section class="model-manual">${preview ? (figureCards(preview) || '<p class="catalog-empty">当前手册库没有匹配的型号铭牌图。</p>') : '<p class="catalog-empty">正在查找手册原图…</p>'}</section>`:""}
        <div class="model-card-flow">${found.map(item=>this.rigDraft ? this.modelCard(product,item.code) :
          `<div class="model-entry">${this.modelCard(product,item.code)}
            <button class="quiet model-figure-button" data-equip="manual" data-model="${e(item.code)}" aria-label="查看 ${e(item.code)} 铭牌图">铭牌图</button></div>`).join("")}</div>
        ${found.length?"":'<p class="catalog-empty">这个系列暂无匹配的公开型号。可按实物铭牌添加。</p>'}
        <form class="custom-model" data-equip-form="model"><label>补充铭牌型号<input name="model" type="text" maxlength="72" placeholder="例如 SV660NS2R8I" required></label><button class="secondary">${this.rigDraft?"加入组合":"添加型号"}</button></form>`;
    }
    const found = this.meta.products.filter(item=>(!this.group || item.group===this.group)
      && matches([item.code,item.title,item.group,...item.models.map(model=>model.code)].join(" "),this.query));
    return `<div class="list-caption">${found.length} 个产品系列</div><div class="product-card-flow">
      ${found.slice(0,this.limit).map(item=>`<button class="product-card" data-equip="series" data-series="${e(item.id)}"><span class="product-art">${productPhoto(item)}</span>
      <span class="product-info"><small>${e(item.group)}</small><strong>${e(item.code)}</strong><span>${e(item.title)}</span><b>查看型号 →</b></span></button>`).join("")}
      </div>${found.length>this.limit?'<button class="secondary load-products" data-equip="more">显示更多系列</button>':""}
      ${found.length?"":'<p class="catalog-empty">没有匹配的产品系列。</p>'}`;
  }

  modelCard(product, model) {
    const key = partKey({series:product.id,model});
    const picked = this.selected.some(part=>partKey(part)===key);
    return `<button class="model-card ${picked&&!this.rigDraft?"picked":""}" data-equip="model" data-model="${e(model)}" data-series="${e(product.id)}"
      ${this.rigDraft?'draggable="true"':`aria-pressed="${picked}"`}>
      <span class="model-visual">${productPhoto(product,"model")}</span><span class="model-label"><strong>${e(model)}</strong>
      <small>${e(product.code)} · ${e(product.group)}</small></span><span class="model-check" aria-hidden="true">${this.rigDraft?"⠿":picked?"✓":"＋"}</span></button>`;
  }

  builder() {
    const rig = this.rigDraft;
    return `<aside class="rig-builder"><form id="rig-form" data-equip-form="rig"><label>组合名称<input name="name" type="text" maxlength="45" value="${e(rig.name)}" placeholder="例如 封边机一号线" required></label></form>
      <div class="rig-board" data-drop-board><div class="rig-board-title"><strong>设备画布</strong><span>${rig.parts.length} 个部件</span></div>
      ${rig.parts.length?rig.parts.map((part,index)=>`<div draggable="true" data-position="${index}" class="rig-part">
        <span class="drag-grip" aria-hidden="true">⠿</span><span class="model-label"><strong>${e(part.model)}</strong><small>${e(this.byId.get(part.series).code)}</small></span>
        <button class="icon" aria-label="上移 ${e(part.model)}" data-equip="up" data-position="${index}" ${index===0?"disabled":""}>↑</button>
        <button class="icon" aria-label="移除部件 ${e(part.model)}" data-equip="remove" data-position="${index}">×</button></div>`).join("") :
        '<p class="drop-hint">把型号卡片拖到这里，也可点按型号加入。触屏拖动卡片右侧的 ⠿。</p>'}</div>
      <div class="rig-actions"><button class="quiet" data-equip="cancel-rig">取消</button><button class="primary" form="rig-form">保存设备组合</button></div></aside>`;
  }

  rigList() {
    return `<div class="rig-list">${this.rigs.map(rig=>`<article class="rig-card">
      <div><span class="industry-icon" aria-hidden="true">▦</span><h3>${e(rig.name)}</h3></div>
      <div class="rig-parts">${rig.parts.map(part=>this.badge(part)).join("")}</div>
      <div class="rig-actions"><button class="quiet" data-equip="delete-rig" data-id="${e(rig.id)}">删除</button><button class="secondary" data-equip="edit-rig" data-id="${e(rig.id)}">编辑</button>
      <button class="primary" data-equip="select-rig" data-id="${e(rig.id)}">选用组合</button></div></article>`).join("") ||
      '<div class="catalog-empty">还没有设备组合。点击「搭建设备组合」从产品目录添加部件。</div>'}</div>`;
  }

  input(event) {
    if (event.target.id==="equipment-search") {
      this.query = event.target.value;
      this.limit = 36;
      this.host.querySelector(".library-list").innerHTML = this.cards();
      this.host.querySelector(".library-scroll").scrollTop = 0;
    }
    if (event.target.name==="name" && this.rigDraft) this.rigDraft.name = event.target.value;
  }

  submit(event) {
    event.preventDefault();
    if (event.target.dataset.equipForm==="model") {
      const input = event.target.elements.model;
      const model = input.value.trim().toUpperCase();
      if (!/^[A-Z0-9][A-Z0-9 +.\/_-]{0,71}$/.test(model)) {
        input.setCustomValidity("请输入由字母、数字和型号分隔符组成的铭牌型号。");
        input.reportValidity();
        input.oninput = () => input.setCustomValidity("");
        return;
      }
      this.model({series:this.series,model},true);
    }
    if (event.target.dataset.equipForm==="rig") {
      const input = event.target.elements.name;
      const name = input.value.trim();
      if (!name || this.rigDraft.parts.length<2) {
        input.setCustomValidity(name?"组合至少需要两个部件。":"请输入组合名称。");
        input.reportValidity();
        input.oninput = () => input.setCustomValidity("");
        return;
      }
      const saved = {...this.rigDraft,name};
      const at = this.rigs.findIndex(rig=>rig.id===saved.id);
      if (at>=0) this.rigs.splice(at,1,saved);
      else this.rigs.push(saved);
      this.onConfirm(this.target,null,this.rigs);
      this.rigDraft = null;
      this.view = "rigs";
      this.render();
    }
  }

  model(part, force=false) {
    if (this.rigDraft) {
      if (this.rigDraft.parts.length<24) this.rigDraft.parts.push(part);
    } else {
      const key = partKey(part);
      const exists = this.selected.some(item=>partKey(item)===key);
      if (exists && !force) this.selected = this.selected.filter(item=>partKey(item)!==key);
      if (!exists && this.selected.length<24) this.selected.push(part);
    }
    this.render();
  }

  click(event) {
    if (this.skipClick) {
      this.skipClick = false;
      return;
    }
    const button = event.target.closest("[data-equip]");
    if (!button) return;
    const data = button.dataset;
    const item = this.rigs.find(rig=>rig.id===data.id);
    const index = Number(data.position);
    switch (data.equip) {
      case "close": this.host.close(); return;
      case "confirm": this.onConfirm(this.target,this.selected,this.rigs); this.host.close(); return;
      case "clear": this.selected = []; break;
      case "unselect": this.selected = this.selected.filter(part=>partKey(part)!==data.key); break;
      case "catalog": this.view = "catalog"; break;
      case "rigs": this.view = "rigs"; break;
      case "filter": this.group = data.group; this.limit = 36; break;
      case "series": this.series = data.series; this.query = ""; this.preview=""; break;
      case "back": this.series = ""; this.query = ""; this.preview=""; break;
      case "manual": this.showManual(data.model); return;
      case "more": this.limit += 36; break;
      case "model": this.model({series:data.series,model:data.model}); return;
      case "new-rig":
        this.rigDraft = {id:Date.now().toString(36),name:"",parts:[]};
        this.view = "catalog"; this.series = ""; this.query = ""; this.group = ""; break;
      case "edit-rig":
        this.rigDraft = {...item,parts:[...item.parts]};
        this.view = "catalog"; break;
      case "cancel-rig": this.rigDraft = null; this.view = "rigs"; break;
      case "remove": this.rigDraft.parts.splice(index,1); break;
      case "up": this.move(index,index-1); break;
      case "delete-rig": this.rigs.splice(this.rigs.indexOf(item),1); this.onConfirm(this.target,null,this.rigs); break;
      case "select-rig": {
        const parts = new Map([...this.selected,...item.parts].map(part=>[partKey(part),part]));
        this.selected = [...parts.values()].slice(0,24);
        break;
      }
    }
    this.render();
    if (["filter","series","back"].includes(data.equip)) this.host.querySelector(".library-scroll").scrollTop = 0;
  }

  async showManual(model) {
    if (this.preview===model) {this.preview=""; this.render(); return;}
    this.preview = model;
    this.render();
    if (this.manuals.has(model)) return;
    try {
      const response = await fetch("/api/manual-figures?model="+encodeURIComponent(model));
      if (!response.ok) throw new Error();
      this.manuals.set(model,await response.json());
    } catch {
      this.manuals.set(model,[]);
    }
    if (this.preview===model && this.host.open) this.render();
  }

  move(from, to) {
    const parts = this.rigDraft.parts;
    const [part] = parts.splice(from,1);
    parts.splice(to,0,part);
  }

  dragStart(event) {
    const node = event.target.closest("[draggable=true]");
    if (!node || !this.rigDraft) return;
    const {series,model,position} = node.dataset;
    this.drag = series ? {part:{series,model}} : {from:Number(position)};
    event.dataTransfer.setData("text/plain",model || "设备部件");
    event.dataTransfer.effectAllowed = series?"copy":"move";
    node.classList.add("dragging");
  }

  dragOver(event) {
    const board = event.target.closest("[data-drop-board]");
    if (!board || !this.drag) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = this.drag.part?"copy":"move";
    board.classList.add("drop-active");
  }

  drop(event) {
    if (!event.target.closest("[data-drop-board]") || !this.drag) return;
    event.preventDefault();
    const drag = this.drag;
    const target = event.target.closest(".rig-part");
    this.cleanDrag();
    if (drag.part) this.model(drag.part,true);
    else {
      this.move(drag.from,target ? Number(target.dataset.position) : this.rigDraft.parts.length-1);
      this.render();
    }
  }

  cleanDrag() {
    this.drag = null;
    this.host.querySelectorAll(".dragging,.drop-active").forEach(item=>item.classList.remove("dragging","drop-active"));
  }

  touchStart(event) {
    if (!this.rigDraft || event.pointerType!=="touch") return;
    const handle = event.target.closest(".model-check,.drag-grip");
    const card = handle && handle.closest("[draggable=true]");
    if (!card) return;
    const {series,model,position} = card.dataset;
    this.touch = {id:event.pointerId,x:event.clientX,y:event.clientY,handle,
      drag:series?{part:{series,model}}:{from:Number(position)}};
    handle.setPointerCapture(event.pointerId);
  }

  touchMove(event) {
    const touch = this.touch;
    if (!touch || touch.id!==event.pointerId) return;
    if (!this.ghost && Math.hypot(event.clientX-touch.x,event.clientY-touch.y)<10) return;
    if (!this.ghost) {
      this.ghost = document.createElement("div");
      this.ghost.className = "drag-preview";
      this.ghost.textContent = touch.drag.part ? touch.drag.part.model : this.rigDraft.parts[touch.drag.from].model;
      this.host.appendChild(this.ghost);
    }
    this.ghost.style.transform = `translate(${event.clientX+10}px,${event.clientY+9}px)`;
    const hit = document.elementFromPoint(event.clientX,event.clientY);
    const board = this.host.querySelector("[data-drop-board]");
    board.classList.toggle("drop-active", Boolean(hit && hit.closest("[data-drop-board]")));
  }

  touchEnd(event) {
    if (!this.touch || this.touch.id!==event.pointerId) return;
    const drag = this.touch.drag;
    const moved = Boolean(this.ghost);
    const hit = moved ? document.elementFromPoint(event.clientX,event.clientY) : null;
    this.clearTouch();
    if (!moved) return;
    this.skipClick = true;
    setTimeout(() => {this.skipClick = false;},300);
    if (!hit || !hit.closest("[data-drop-board]")) return;
    if (drag.part) this.model(drag.part,true);
    else {
      const target = hit.closest(".rig-part");
      this.move(drag.from,target?Number(target.dataset.position):this.rigDraft.parts.length-1);
      this.render();
    }
  }

  clearTouch() {
    this.touch = null;
    if (this.ghost) this.ghost.remove();
    this.ghost = null;
    const board = this.host.querySelector("[data-drop-board]");
    if (board) board.classList.remove("drop-active");
  }
}
