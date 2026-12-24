import {escapeHTML as e} from "./render.js";

const $ = selector=>document.querySelector(selector);
const panel = $("#panel"), body = $("#body"), viewport = $("#viewport"), modal = $("#modal");
const small = matchMedia("(max-width:820px)");
const networks = ["EtherCAT","CAN","CANopen","CANlink","RS-485","以太网","脉冲","驱动输出","待确认"];
const templates = [
  ["通用上位机","主控","plc"],["通用执行机构","执行机构","product-320"],
  ["伺服驱动器","伺服","servo"],["触摸屏","人机界面","hmi"],
  ["远程 I/O","I/O","io"],["其他设备","设备","inverter"]
];
const specs = [
  [/^SV630N/,"EtherCAT","SV630 系列伺服 · 第 6 页"],
  [/^SV630C/,"CANopen","SV630 系列伺服 · 第 13 页"],
  [/^SV630A/,"CANlink","SV630 系列伺服 · 第 13 页"],
  [/^SV660N/,"EtherCAT","SV660N 系列手册"],
  [/^SV660C-PS/,"CANopen","SV660P/C-PS 用户手册 · 第 2 页"],
  [/^AM600-(RTU-ECT|4PME|0808ETNE|1616ETNE|2HCE)/,"EtherCAT","AM600 通讯模块手册"]
];
const exampleModels = [
  {code:"SV630NS2R8I",power:"400W"}, {code:"SV630NS5R5I",power:"750W"}
];
const id = ()=>Array.from(crypto.getRandomValues(new Uint32Array(3))).join("-");
const spec = code=>specs.find(row=>row[0].test(code.toUpperCase())) || [];
const blank = ()=>({nodes:[],links:[],machine:"",maker:"",evidence:[],warnings:[],alternatives:{}});
let role = localStorage.getItem("automation.role.v1");
try {role=JSON.parse(role);} catch {role="";}
$("#role").value = role || "engineer";
role=$("#role").value;
let graph=blank(), selected="", edge=-1, zoom=1, pending="", gesture=null, dirty=false;
let products=[], cards=[], tab="catalog", history=[], series="", query="", filter="", limit=36;
const current = ()=>graph.nodes.find(n=>n.id===selected);
const node = key=>graph.nodes.find(n=>n.id===key);
const key = ()=>"automation.topology.v1."+role;
const saved = ()=>JSON.parse(localStorage.getItem(key())||"[]");
const status = message=>{$("#status").textContent=message;};
const leave = ()=>!dirty || confirm("当前拓扑尚未保存，放弃本次修改？");
function checkpoint(){
  history.push(JSON.stringify(graph));
  if (history.length>25) history.shift();
  dirty=true;
}
function present(title, html){
  $("#content").innerHTML=`<h2>${e(title)}</h2>${html}`;
  if(!modal.open) modal.showModal();
}
$("#exit").onclick=()=>modal.close();
function reset(data,unsaved=false){
  graph=data;
  selected=pending="";
  edge=-1;
  history=[];
  dirty=unsaved;
  modal.close();
  panel.classList.remove("visible");
  series=query=filter="";
  show(unsaved?"review":"catalog",false);
  fit();
}
function bounds(){
  return [Math.max(420,...graph.nodes.map(n=>n.x+215)),Math.max(330,...graph.nodes.map(n=>n.y+150))];
}
function fit(){
  const [w,h]=bounds();
  zoom=Math.min(1,Math.max(.24,Math.min(viewport.clientWidth/w,viewport.clientHeight/h)));
  viewport.scrollTo(0,0);
  draw();
}
function photo(n){
  const art=n.image || (templates.find(t=>t[1]===n.kind)||templates[5])[2]+".webp";
  return `<img draggable="false" src="/media/${e(art)}" alt="">`;
}
function draw(){
  $("#title").textContent=(graph.machine||"未命名设备")+(dirty?" · 未保存":"");
  $("#undo").disabled=!history.length;
  $("#empty").hidden=!!graph.nodes.length;
  $("#fit").textContent=Math.round(zoom*100)+"% · 适配";
  const [w,h]=bounds();
  const width=Math.max(w+200,viewport.clientWidth/zoom), height=Math.max(h+180,viewport.clientHeight/zoom);
  Object.assign($("#paper").style,{width:width*zoom+"px",height:height*zoom+"px"});
  Object.assign($("#canvas").style,{width:width+"px",height:height+"px",transform:"scale("+zoom+")"});
  $("#nodes").innerHTML=graph.nodes.map(n=>`<div class="node ${selected===n.id?"active":""}" data-id="${e(n.id)}" style="left:${n.x}px;top:${n.y}px">
    ${photo(n)}<div><strong>${e(n.label)}</strong><small>${e(n.model||"型号未指定")}</small><em>${e(n.power||n.kind)}</em></div>
    <button data-pin="${e(n.id)}" aria-label="从此设备连线">+</button></div>`).join("");
  wires();
  status(pending?"请选择目标设备，或拖动到目标后松开":`${graph.nodes.length} 个设备  ·  ${graph.links.length} 条连接  ·  ${graph.links.filter(l=>l.review).length} 条待核对。拖动节点下方的 + 连线，点线修改网络。`);
}
function wires(pointer){
  const paths=[],labels=[];
  graph.links.forEach((l,i)=>{
    const a=node(l.a), b=node(l.b);
    const horiz=Math.abs(b.y-a.y)<110;
    const right=b.x>a.x;
    const x=a.x+(horiz?(right?176:0):88), y=a.y+(horiz?47:94);
    const u=b.x+(horiz?(right?0:176):88), v=b.y+(horiz?47:0);
    const mid=(y+v)/2;
    const lane=Math.max(20,Math.min(y,v)-76);
    const d=horiz&&Math.abs(x-u)>130 ? `M${x} ${y} V${lane} H${u} V${v}` :
      `M${x} ${y} V${mid} H${u} V${v}`;
    const tx=horiz?(x+u)/2:u, ty=horiz?(Math.abs(x-u)>130?lane:y-18):mid+23;
    paths.push(`<path class="${i===edge?"chosen":""}" d="${d}"/><path data-edge="${i}" class="hit" d="${d}"/>`);
    labels.push(`<g data-edge="${i}" transform="translate(${tx} ${ty})"><rect x="-51" y="-12" width="102" height="24" rx="6" fill="${i===edge?"#1259bc":l.review?"#fff3d7":"#d8f5ee"}"/><text y="5" text-anchor="middle" fill="${i===edge?"white":"#193b62"}">${e(l.net)}${l.review?" ?":""}</text></g>`);
  });
  if(pointer) paths.push(`<path class="chosen" d="M${node(pending).x+88} ${node(pending).y+94} L${pointer.x} ${pointer.y}"/>`);
  $("#wires").innerHTML=paths.join("")+labels.join("");
}
function show(name,open=true){
  tab=name;
  if(open)panel.classList.add("visible");
  panel.querySelectorAll("nav [data-tab]").forEach(b=>b.classList.toggle("active",b.dataset.tab===tab));
  if(name==="catalog"){
    body.innerHTML=`<input id="q" placeholder="系列、型号或参数，如 400W" value="${e(query)}">
    <select id="net"><option value="">全部网络</option>${networks.slice(0,-1).map(n=>`<option ${filter===n?"selected":""}>${n}</option>`).join("")}</select>
    <div id="catalog"></div>`;
    $("#q").oninput=event=>{query=event.target.value;limit=36;catalog();};
    $("#net").onchange=event=>{filter=event.target.value;limit=36;catalog();};
    catalog();
  }else if(name==="edit") edit();
  else review();
  body.scrollTop=0;
}
function catalog(){
  const words=query.trim().toLowerCase().replace(/(\d+(?:\.\d+)?)\s*(kw|千瓦|w|瓦)/g,
    (_,value,unit)=>Number(value)*(unit==="kw"||unit==="千瓦"?1000:1)+"w").split(/\s+/);
  const match=text=>words.every(word=>text.toLowerCase().includes(word));
  const generic=templates.map(([label,kind,image])=>({label,kind,image:image+".webp",model:""}));
  const found=[];
  for(const p of products){
    if(series && p.id!==series)continue;
    const models=p.models.slice();
    if(p.code==="SV630")for(const model of exampleModels){
      if(!models.some(m=>m.code===model.code)) models.push(model);
    }
    const heading=[p.group,p.code,p.title].join(" ");
    const kind=({servo:"伺服",plc:"主控",io:"I/O",hmi:"人机界面"})[p.device]||"设备";
    const common={series:p.id,kind,image:p.image,label:p.code};
    if(!series&&!filter&&match(heading)){
      found.push({...common,folder:true,model:p.title});
      continue;
    }
    for(const m of models){
      const power=m.power||"";
      const net=spec(m.code)[1]||"";
      if(filter && net!==filter && !(filter==="CAN"&&net.startsWith("CAN")))continue;
      if(match([heading,m.code,power,net].join(" ")))found.push({...common,model:m.code,power});
    }
  }
  cards=(!series&&!filter?generic.filter(c=>match(c.label)):[]).concat(found.slice(0,limit));
  $("#catalog").innerHTML=`<p>${series?'<button id="all">‹ 全部系列</button>':"点系列选型号，或直接拖到画布"} · ${found.length}</p>
    <div class="palette">${cards.map((c,i)=>`<button data-card="${i}" draggable="true">${photo(c)}
    <strong>${e(c.folder||!c.model?c.label:c.model)}</strong><small>${e(c.folder?c.model+" ›":[c.power,spec(c.model)[1]||c.kind].join(" "))}</small></button>`).join("")}</div>
    ${!cards.length?"<p>暂无匹配，可添加通用设备后填写铭牌型号。</p>":""}
    ${found.length>limit?'<button id="expand">更多产品</button>':""}
    <p>参数筛选仅覆盖已标注规格的型号。未知协议请在连线上指定。</p>`;
}
function add(card,point){
  checkpoint();
  const count=graph.nodes.length;
  const n={...card,id:id(),ports:{},x:point?Math.max(0,point.x-88):32+count%4*220,y:point?Math.max(0,point.y-47):42+Math.floor(count/4)*176};
  if(n.folder){n.model="";delete n.folder;}
  graph.nodes.push(n);
  selected=n.id;edge=-1;pending="";
  draw();
  if(!point)viewport.scrollTo(Math.max(n.x*zoom-30,0),Math.max(n.y*zoom-50,0));
  show("edit",false);
  if(small.matches)panel.classList.remove("visible");
}
function portType(net){return net.startsWith("CAN")?"CAN":net;}
function suggestions(a,b){
  const from=spec(a.model)[1], to=spec(b.model)[1];
  const modelNet=to||from;
  if([a.kind,b.kind].includes("伺服")&&[a.kind,b.kind].includes("执行机构"))return "驱动输出";
  if(from&&to&&from!==to)return "待确认";
  if(modelNet && [a,b].some(n=>n.ports[portType(modelNet)]===0))return "待确认";
  if(modelNet)return modelNet;
  const possible=Object.keys(a.ports).filter(k=>a.ports[k]>0&&b.ports[k]!==0);
  return possible.length===1?possible[0]:"待确认";
}
function connect(target){
  const a=node(pending), b=node(target);
  pending="";
  if(!a||!b||a===b){draw();return;}
  edge=graph.links.findIndex(l=>(l.a===a.id&&l.b===b.id)||(l.a===b.id&&l.b===a.id));
  if(edge<0){
    checkpoint();
    edge=graph.links.push({a:a.id,b:b.id,net:suggestions(a,b),review:true,port:1})-1;
  }
  selected="";draw();show("edit");
}
function issue(l){
  if(l.net!=="待确认"&&l.net!=="驱动输出"&&graph.links.some(other=>
    other.a===l.a&&other.b!==l.b&&other.port===l.port&&portType(other.net)===portType(l.net)&&
    other.net!==l.net&&!other.review))return "起点的同一端口已选其他协议，请核对端口。";
  for(const [n,port] of [[node(l.a),l.port],[node(l.b),l.endPort||1]]){
    const type=portType(l.net);
    if(n.ports[type]!==undefined && n.ports[type]<port)return n.label+" 的 "+type+" 端口数量不足。";
    const known=spec(n.model)[1];
    if(known && !["待确认","驱动输出",known,portType(known)].includes(l.net))return n.label+" 的已知网络为 "+known+"，请核对。";
  }
  return "";
}
function edit(){
  const l=graph.links[edge], n=current();
  if(l){
    const a=node(l.a),b=node(l.b);
    body.innerHTML=`<h3>${e(a.label)} → ${e(b.label)}</h3>
      <form id="wire-form"><label>连接网络<select name="net">${networks.map(net=>`<option ${net===l.net?"selected":""}>${net}</option>`).join("")}</select></label>
      <label>起点端口编号<input name="port" type="number" min="1" max="256" value="${l.port}" required></label>
      <label>终点端口编号<input name="endPort" type="number" min="1" max="256" value="${l.endPort||1}" required></label>
      <p>同一端口号表示共用一条逻辑总线。</p>
      <p>建议：${e(suggestions(a,b))}。${e([spec(a.model)[2],spec(b.model)[2]].filter(Boolean).join(" / ")||"协议未知，请核对实物。")}</p>
      <p class="warning" id="problem">${e(issue(l))}</p>
      <button class="primary">确认连接</button><button type="button" id="remove">删除连接</button></form>`;
    $("#wire-form").onsubmit=event=>{
      event.preventDefault();
      const values=new FormData(event.target);
      const changed={...l,net:values.get("net"),port:Number(values.get("port")),endPort:Number(values.get("endPort"))};
      const warning=issue(changed);
      if(warning && !confirm(warning+" 保留为待核对？"))return;
      checkpoint();changed.review=!!warning||changed.net==="待确认";
      graph.links[edge]=changed;draw();edit();
      status(changed.review?"已保留为待核对":"连接已确认");
    };
  }else if(n){
    const choices=graph.alternatives[n.axis]||[];
    const models=[];
    for(const p of products){
      if(n.series ? p.id===n.series : n.kind==="伺服" ? p.device==="servo" : n.model&&n.model.startsWith(p.code)){
        for(const m of p.models)models.push(m.code);
        if(p.code==="SV630")models.push(...exampleModels.map(m=>m.code));
      }
    }
    body.innerHTML=`<h3>设备属性</h3><form id="node-form">
    <label>位置 / 名称<input name="label" maxlength="48" required value="${e(n.label)}"></label>
    <label>型号（可留空）<input name="model" id="model" maxlength="72" value="${e(n.model)}" placeholder="输入型号或选择下方候选"></label>
    <div id="variants"></div>
    ${choices.map(([model,power,source])=>`<button type="button" class="option" data-option="${e(model)}" data-power="${e(power)}">${e(model+" "+power+" · "+source)}</button>`).join("")}
    <p>${e(n.source||"手工添加")} ${e(spec(n.model)[2]||"")}</p>
    <label>额定功率<input name="power" maxlength="18" value="${e(n.power||"")}" placeholder="如 400W"></label>
    <h4>端口数量 · 留空表示未知</h4><div class="ports">${["RS-485","EtherCAT","CAN","以太网"].map(net=>`<label>${net}<input type="number" name="${net}" min="0" max="256" value="${n.ports[net]===undefined?"":n.ports[net]}"></label>`).join("")}</div>
    <button class="primary">应用属性</button><button type="button" id="remove">删除节点</button></form>
    <h4>连接到另一设备</h4>${graph.nodes.filter(v=>v!==n).map(v=>`<button class="option" data-target="${v.id}">${e(v.label+" "+v.model)}</button>`).join("")}`;
    function variants(){
      const value=$("#model").value.toUpperCase();
      $("#variants").innerHTML=models.filter(m=>m.includes(value)).slice(0,6).map(m=>`<button type="button" class="option" data-option="${e(m)}">${e(m)}</button>`).join("");
    }
    $("#model").oninput=variants;
    variants();
    $("#node-form").onsubmit=event=>{
      event.preventDefault();
      const form=new FormData(event.target);
      checkpoint();
      n.label=form.get("label").trim()||n.kind;
      const code=form.get("model").trim().toUpperCase();
      const modelChanged=n.model!==code;
      if(modelChanged)n.source="人工更正";
      n.model=code;n.power=form.get("power").trim();
      n.ports={};
      for(const name of ["RS-485","EtherCAT","CAN","以太网"])if(form.get(name)!=="")n.ports[name]=Number(form.get(name));
      n.checked=true;
      graph.links.filter(l=>l.a===n.id||l.b===n.id).forEach(l=>{
        if(modelChanged)l.review=true;
        if(l.review && (modelChanged||l.net==="待确认"))l.net=suggestions(node(l.a),node(l.b));
        if(issue(l))l.review=true;
      });
      draw();edit();status("已应用设备属性，请保存拓扑。");
    };
  }else{body.innerHTML="<p>点击节点或连线编辑属性。</p>";return;}
  $("#remove").onclick=()=>{
    checkpoint();
    if(n){
      graph.nodes=graph.nodes.filter(v=>v!==n);
      graph.links=graph.links.filter(l=>l.a!==n.id&&l.b!==n.id);
    }else graph.links.splice(edge,1);
    selected=pending="";edge=-1;draw();show("catalog");
  };
}
function review(){
  body.innerHTML=`<h3>${e(graph.file||"手工拓扑")}</h3>
    <p>${e(graph.maker||"主机厂待补")} · ${e(graph.machine||"未命名")}</p>
    ${graph.preview?`<img class="preview" alt="报告拓扑原图" src="data:image/jpeg;base64,${graph.preview}">`:""}
    ${graph.warnings.map(w=>{
      const resolved=graph.nodes.some(n=>n.axis&&n.checked&&w.startsWith(n.axis+" 型号冲突"));
      return `<p class="${resolved?"":"warning"}">${e(resolved?w.split(" ")[0]+" · 已人工核对型号":w)}</p>`;
    }).join("")}
    ${role==="engineer" && graph.file && graph.maker?'<button id="compare">比对同厂报告</button>':""}
    ${graph.evidence.map(w=>`<p>${e(w)}</p>`).join("")}
    <h4>设备清单</h4>${graph.nodes.map(n=>`<button class="option" data-pick="${n.id}">${e(n.label+" · "+(n.model||"待补型号"))} ${n.checked?"✓":""}</button>`).join("")}
    <h4>连接核对</h4>${graph.links.map((l,i)=>`<button class="option" data-line="${i}">${e(node(l.a).label+" → "+node(l.b).label+" · "+l.net)} ${l.review?"待核对":"✓"}<br>${e(issue(l))}</button>`).join("")}`;
}
function point(event){
  const rect=$("#canvas").getBoundingClientRect();
  return {x:Math.round((event.clientX-rect.left)/zoom),y:Math.round((event.clientY-rect.top)/zoom)};
}
body.ondragstart=event=>{
  const button=event.target.closest("[data-card]");
  if(button)event.dataTransfer.setData("text/plain",button.dataset.card);
};
viewport.ondragover=event=>event.preventDefault();
viewport.ondrop=event=>{
  event.preventDefault();
  const card=cards[event.dataTransfer.getData("text/plain")];
  if(card)add(card,point(event));
};
function pick(id){
  edge=-1;selected=id;draw();show("edit");
}
viewport.onpointerdown=event=>{
  const el=event.target.closest("[data-id]");
  if(!el)return;
  const n=node(el.dataset.id);
  if(event.target.closest("[data-pin]"))pending=n.id;
  const pos=point(event);
  gesture={id:n.id,start:pos,dx:pos.x-n.x,dy:pos.y-n.y,pointer:event.pointerId};
  viewport.setPointerCapture(event.pointerId);
};
viewport.onpointermove=event=>{
  if(!gesture||event.pointerId!==gesture.pointer)return;
  const p=point(event);
  if(!gesture.moved&&Math.hypot(p.x-gesture.start.x,p.y-gesture.start.y)<5)return;
  if(!gesture.moved&&!pending)checkpoint();
  gesture.moved=true;
  if(pending){wires(p);return;}
  const n=node(gesture.id);
  n.x=Math.max(0,p.x-gesture.dx);n.y=Math.max(0,p.y-gesture.dy);
  draw();
};
viewport.onpointerup=event=>{
  if(!gesture)return;
  const g=gesture;gesture=null;
  if(pending){
    const el=document.elementFromPoint(event.clientX,event.clientY);
    const dest=el&&el.closest("[data-id]");
    if(dest&&dest.dataset.id!==pending)connect(dest.dataset.id);
    else {wires();status("点击另一台设备完成连线，点空白取消。");}
  }else if(!g.moved){
    if(small.matches)setTimeout(()=>pick(g.id),50);
    else pick(g.id);
  }
};
viewport.onpointercancel=()=>{gesture=null;pending="";draw();};
viewport.onclick=event=>{
  const line=event.target.closest("[data-edge]");
  if(line){
    pending=selected="";edge=Number(line.dataset.edge);draw();show("edit");
  }else if(event.target.id==="wires"){pending="";draw();}
};
body.onclick=event=>{
  const b=event.target.closest("button");
  if(!b)return;
  const data=b.dataset;
  if(data.card!==undefined){
    const card=cards[data.card];
    if(!card.folder)return add(card);
    series=card.series;query="";show("catalog");
    $("#catalog").insertAdjacentHTML("afterbegin",'<button id="series-node">添加此系列，稍后定型号</button>');
    $("#series-node").onclick=()=>add(card);
  }
  if(b.id==="all"){series=query=filter="";show("catalog");}
  if(b.id==="expand"){limit+=36;catalog();}
  if(b.id==="compare")return compare();
  if(data.option){
    $("#model").value=data.option;
    $("#node-form").dataset.changed="1";
    if(data.power)$("#node-form").elements.power.value=data.power;
  }
  if(data.target){pending=selected;connect(data.target);}
  if(data.pick)pick(data.pick);
  if(data.line!==undefined){edge=Number(data.line);selected="";draw();show("edit");}
};
panel.querySelector("nav").onclick=event=>{
  if(event.target.dataset.tab)show(event.target.dataset.tab);
};
$("#close-panel").onclick=()=>panel.classList.remove("visible");
$("#panel-toggle").onclick=()=>show("catalog");
$("#start").onclick=()=>add({label:"通用上位机",kind:"主控",model:""});
$("#new").onclick=()=>{if(leave())reset(blank());};
$("#undo").onclick=()=>{
  if(history.length){
    graph=JSON.parse(history.pop());dirty=true;
    selected=pending="";edge=-1;draw();show("review",false);
  }
};
$("#more").onclick=()=>{zoom=Math.min(1.8,zoom*1.2);draw();};
$("#less").onclick=()=>{zoom=Math.max(.18,zoom/1.2);draw();};
$("#fit").onclick=fit;
function preview(d){
  present("核对报告提取结果",`<p>${e(d.file)}</p>
    <label>主机厂<input id="maker" value="${e(d.maker)}"></label>
    <label>设备名称<input id="machine" value="${e(d.machine)}"></label>
    <p>${d.nodes.length} 个节点 · ${d.links.length} 条候选连接</p>
    ${d.preview?`<img class="preview" alt="拓扑图原件" src="data:image/jpeg;base64,${d.preview}">`:""}
    ${d.warnings.map(w=>`<p class="warning">${e(w)}</p>`).join("")}
    ${d.evidence.map(w=>`<p>${e(w)}</p>`).join("")}
    <button class="primary" id="create">生成可编辑草稿</button>`);
  $("#create").onclick=()=>{
    if(!leave())return;
    d.maker=$("#maker").value;d.machine=$("#machine").value;
    reset(d,true);
  };
}
async function compare(){
  present("同厂报告比对","<p>正在按主机厂和轴名匹配…</p>");
  let reports;
  try{
    const response=await fetch("/api/topology/reports",{headers});
    if(!response.ok)throw Error();
    reports=await response.json();
  }catch{present("同厂报告比对","<p>读取报告失败，请检查本地服务。</p>");return;}
  if(!modal.open||role!=="engineer")return;
  const makers=graph.maker.split("，");
  const options=reports.filter(d=>d.file!==graph.file&&makers.includes(d.maker));
  const html=options.map((d,i)=>`<button class="option" data-other="${i}">${e(d.file)} · ${e(d.machine)}</button>`).join("");
  present("同厂报告比对",html||"<p>本机样例中没有同厂的其他报告。</p>");
  $("#content").querySelectorAll("[data-other]").forEach(button=>button.onclick=()=>{
    const other=options[button.dataset.other];
    const changes=[];
    const rows=[];
    for(const drive of graph.nodes.filter(n=>n.axis)){
      const peer=other.nodes.find(n=>n.axis===drive.axis);
      if(!peer)continue;
      const motorFor=(d,servo)=>{
        const connection=d.links.find(l=>l.a===servo.id&&l.net==="驱动输出");
        return connection&&d.nodes.find(n=>n.id===connection.b);
      };
      const motor=motorFor(graph,drive), source=motorFor(other,peer);
      const same=drive.model && drive.model===peer.model;
      if(same && motor && !motor.model && source && source.model)changes.push([motor,source.model]);
      rows.push(`<p>${e(drive.axis)} · ${e(drive.model)} / ${e(peer.model)} · ${same?"型号相同":"请核对差异"}<br>对方电机：${e(source&&source.model||"未标明")}</p>`);
    }
    present("确认同一台设备后再补齐",`<p>${e(other.file)} · ${e(other.machine)}</p>
      ${other.preview?`<img class="preview" src="data:image/jpeg;base64,${other.preview}" alt="原图">`:""}
      ${rows.join("")||"没有匹配的轴。"}
      ${changes.length?`<button class="primary" id="merge">确认同机，补齐 ${changes.length} 个空缺电机型号</button>`:""}`);
    if($("#merge"))$("#merge").onclick=()=>{
      checkpoint();
      for(const [motor,model] of changes){
        motor.model=model;
        motor.source=other.file+" · 同轴推配，待核实";
      }
      graph.evidence.push(other.file+" · 补齐 "+changes.length+" 个电机型号，待核实");
      graph.preview=other.preview||graph.preview;
      modal.close();draw();review();
    };
  });
}
const headers={"X-Workbench-Role":"engineer","X-Workbench-Request":"1"};
async function reports(){
  if(role!=="engineer")return;
  present("从调试报告提取拓扑",`<p>在本机解析公司、机型、轴与产品配置。报告中的个人联系方式不会写入节点。</p>
    <input id="file" type="file" accept=".pptx,.pdf,.docx">
    <p>PPTX / PDF / DOCX · 单份 64 MB 以内</p>
    <div id="feedback"></div><h3>本机报告样例</h3><div id="list"></div>`);
  const feedback=$("#feedback"),list=$("#list");
  $("#file").onchange=async event=>{
    const file=event.target.files[0];
    if(!file)return;
    const form=new FormData();form.append("file",file);
    feedback.textContent="正在拆解报告…";
    try{
      const response=await fetch("/api/topology/reports",{method:"POST",body:form,headers});
      const data=await response.json();
      if(!response.ok)throw Error(data.detail);
      if(modal.open&&feedback.isConnected)preview(data);
    }catch(error){feedback.textContent=error.message;}
  };
  try{
    const data=await (await fetch("/api/topology/reports",{headers})).json();
    list.innerHTML=data.map((d,i)=>`<button class="option" data-report="${i}"><strong>${e(d.file)}</strong><br>${e(d.machine)} · ${d.nodes.length} 个节点</button>`).join("");
    list.onclick=event=>{
      const b=event.target.closest("[data-report]");
      if(b)preview(data[b.dataset.report]);
    };
  }catch{list.textContent="无法读取本机样例";}
}
$("#reports").onclick=$("#examples").onclick=reports;
body.addEventListener("input",event=>{
  const form=event.target.closest("form");
  if(form)form.dataset.changed="1";
});
$("#save").onclick=()=>{
  const editing=body.querySelector("form[data-changed]");
  if(editing){
    if(!editing.reportValidity())return;
    editing.querySelector(".primary").click();
    if(editing.isConnected)return;
  }
  if(!graph.nodes.length)return status("请先添加设备。");
  const engineer=role==="engineer";
  present(engineer?"保存主机厂设备":"保存单台设备",`<form id="save-form">
    <label>设备名称<input required maxlength="80" name="machine" value="${e(graph.machine)}" placeholder="例如 包装机一号线"></label>
    ${engineer?`<label>主机厂标签（多家用逗号分隔）<input required name="maker" maxlength="200" value="${e(graph.maker)}"></label>`:""}
    <p>仅存于当前身份的本机工作台。待核对标记将一同保存。</p>
    <button class="primary">${graph.id?"更新设备":"保存设备"}</button> ${graph.id?'<button id="copy" type="button">另存为新设备</button>':""}</form>`);
  const form=$("#save-form");
  function write(copy){
    if(!form.reportValidity())return;
    const machine=form.elements.machine.value.trim();
    const makers=engineer?Array.from(new Set(form.elements.maker.value.split(/[,，、]/).map(x=>x.trim()).filter(Boolean))):[];
    if(!machine || (engineer&&!makers.length))return;
    const record={...graph,machine,maker:makers.join("，"),id:copy?id():graph.id||id()};
    try{
      localStorage.setItem(key(),JSON.stringify([record,...saved().filter(r=>r.id!==record.id)]));
    }catch{status("本机空间不足，未保存。");modal.close();return;}
    graph=record;dirty=false;history=[];modal.close();draw();show("review",false);
    status("已保存 · "+machine+"。从「已保存」可重新打开。");
  }
  form.onsubmit=event=>{event.preventDefault();write(false);};
  if($("#copy"))$("#copy").onclick=()=>write(true);
};
$("#open").onclick=()=>{
  const records=saved();
  present("本机设备 · "+$("#role").selectedOptions[0].textContent,
    '<input id="lookup" placeholder="搜索主机厂或设备"><div id="records"></div>');
  const list=()=>{
    const term=$("#lookup").value.toLowerCase();
    $("#records").innerHTML=records.map((r,i)=>(r.machine+" "+r.maker).toLowerCase().includes(term)?
      `<button class="option" data-open="${i}"><strong>${e(r.machine)}</strong><br>${e(r.maker)} · ${r.nodes.length} 个节点 · ${r.links.length} 条连接</button>`:"").join("")||"<p>没有匹配的设备。</p>";
  };
  $("#lookup").oninput=list;list();
  $("#records").onclick=event=>{
    const b=event.target.closest("[data-open]");
    if(b&&leave())reset(records[b.dataset.open]);
  };
};
function switchRole(){
  if(!leave()){$("#role").value=role;return;}
  role=$("#role").value;
  $("#reports").hidden=$("#examples").hidden=role!=="engineer";
  localStorage.setItem("automation.role.v1",JSON.stringify(role));
  reset(blank());
}
$("#role").onchange=switchRole;
window.addEventListener("beforeunload",event=>{
  if(dirty){event.preventDefault();event.returnValue="";}
});
switchRole();
fetch("/api/meta").then(response=>response.json()).then(meta=>{
  products=meta.products;
  if(tab==="catalog")catalog();
}).catch(()=>status("产品目录加载失败，仍可使用通用设备。"));

