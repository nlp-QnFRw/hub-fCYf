import {escapeHTML as e} from "./render.js";

export function openLibrary(dialog, sessions, resume, filename, page) {
  const body = dialog.querySelector("#dialog-body");
  dialog.classList.add("library");
  if (!dialog.open) dialog.showModal();
  let query = "", imageUrl, pending, timer;
  const bookmarkKey = "automation.manual-pages.v1";
  let bookmarks = [];
  try {
    const saved = JSON.parse(localStorage.getItem(bookmarkKey)||"[]");
    if (Array.isArray(saved)) bookmarks = saved;
  } catch { /* 仍允许查阅手册 */ }
  function clean() {
    clearTimeout(timer);
    if (pending) pending.abort();
    if (imageUrl) URL.revokeObjectURL(imageUrl);
  }
  dialog.addEventListener("close", ()=>{
    clean();
    dialog.classList.remove("library");
  },{once:true});

  async function load(url, render) {
    clean();
    pending = new AbortController();
    try {
      const response = await fetch(url,{signal:pending.signal});
      if (!response.ok) throw Error("无法读取资料，请检查本地服务或页码。");
      await render(response);
    } catch (error) {
      if (error.name!=="AbortError") body.querySelector(".results").textContent = error.message;
    }
  }

  function reader(file, number, title) {
    const path = encodeURIComponent(file);
    body.innerHTML = `<button class="quiet" id="back-docs">← 返回检索</button>
      <h2>${e(title||file)}</h2>
      <form class="pager">
        <button type="button" class="secondary" id="prev" disabled>上一页</button>
        <input type="number" min="1" required aria-label="页码" value="${Number(number)}">
        <span></span><button class="quiet">跳转</button>
        <button type="button" class="secondary" id="next" disabled>下一页</button>
        <button type="button" class="quiet" id="bookmark" disabled>收藏本页</button>
        <a href="/api/dev/original/${path}#page=${Number(number)}" target="_blank" rel="noopener">PDF 原件 ↗</a>
      </form><div class="results sheet">正在读取原页…</div>`;
    body.querySelector("#back-docs").onclick = search;
    const form = body.querySelector(".pager");
    const input = form.querySelector("input");
    form.onsubmit = event=>{event.preventDefault();reader(file,Number(input.value),title);};
    load(`/api/manuals/${path}/${number}`,async response=>{
      const blob = await response.blob();
      const total = Number(response.headers.get("X-Pages"));
      input.max = total;
      form.querySelector("span").textContent = "/ "+total;
      const prev = form.querySelector("#prev"), next = form.querySelector("#next");
      prev.disabled = number<=1;
      next.disabled = number>=total;
      prev.onclick = ()=>reader(file,number-1,title);
      next.onclick = ()=>reader(file,number+1,title);
      const bookmark = form.querySelector("#bookmark");
      const matches = entry=>entry.file===file && entry.number===number;
      const update = ()=>{bookmark.textContent = bookmarks.some(matches)?"★ 已收藏":"☆ 收藏本页";};
      bookmark.disabled = false;
      update();
      bookmark.onclick = ()=>{
        const changed = bookmarks.some(matches) ? bookmarks.filter(entry=>!matches(entry)) :
          [{file,number,title:title||file},...bookmarks];
        try {
          localStorage.setItem(bookmarkKey,JSON.stringify(changed));
          bookmarks = changed;
          update();
        } catch { bookmark.textContent = "本机保存失败"; }
      };
      imageUrl = URL.createObjectURL(blob);
      const sheet = body.querySelector(".sheet");
      sheet.innerHTML = `<img alt="手册第 ${number} 页，点击缩放" src="${imageUrl}">`;
      sheet.querySelector("img").onclick = ()=>sheet.classList.toggle("zoom");
    });
  }

  function search() {
    body.innerHTML = `<h2>手册与会话搜索</h2><input id="lookup" type="search" maxlength="100"
      aria-label="搜索手册与会话" placeholder="输入型号、参数或报警，如 SV660N 过流" value="${e(query)}">
      <div class="results"></div>`;
    const input = body.querySelector("#lookup");
    const results = body.querySelector(".results");
    function refresh() {
      clean();
      query = input.value.trim();
      results.textContent = "检索中…";
      timer = setTimeout(()=>load("/api/manuals?q="+encodeURIComponent(query),async response=>{
        const docs = await response.json();
        const history = sessions.filter(row=>row.title.toLowerCase().includes(query.toLowerCase())).slice(0,5);
        const saved = bookmarks.filter(entry=>entry.title.toLowerCase().includes(query.toLowerCase()));
        results.innerHTML = saved.map((entry,i)=>`<button class="desk-row" data-book="${i}">★ ${e(entry.title)} · P${Number(entry.number)}</button>`).join("")+
          history.map((row,i)=>`<button class="desk-row" data-row="${i}">会话 · ${e(row.title)} →</button>`).join("")+
          `<h3>官方手册 · ${docs.length} 份</h3>`+docs.map((doc,i)=>`<article>
          <button class="doc-title" data-doc="${i}">${e(doc.title)}</button>
          ${doc.download && doc.download.startsWith("https://")?`<a href="${e(doc.download)}" target="_blank" rel="noopener">官网下载 ↗</a>`:""}
          ${Object.entries(doc.pages||{}).map(([n,text])=>`<button data-doc="${i}" data-n="${n}" class="excerpt"><b>P${n}</b> ${e(text)}</button>`).join("")}</article>`).join("")+
          (docs.length?"":"没有找到匹配手册，试试缩短关键词。");
        results.onclick = event=>{
          const button = event.target.closest("button");
          if (!button) return;
          if (button.dataset.book!==undefined) {
            const entry = saved[button.dataset.book];
            return reader(entry.file,entry.number,entry.title);
          }
          if (button.dataset.row!==undefined) {
            dialog.close();
            return resume(history[button.dataset.row].id);
          }
          const doc = docs[button.dataset.doc];
          reader(doc.filename,Number(button.dataset.n||1),doc.title);
        };
      }),220);
    }
    input.oninput = refresh;
    if (matchMedia("(min-width:851px)").matches) input.focus();
    refresh();
  }
  if (filename) reader(filename,page);
  else search();
}
