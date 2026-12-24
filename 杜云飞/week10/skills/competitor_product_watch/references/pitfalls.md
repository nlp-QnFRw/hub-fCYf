# 踩过的坑（竞品库建设实录）

1. **商城详情页是 JS 渲染**：`mall.siemens.com.cn/pcweb/detailIndex/*.html` 用 httpx 只能拿到 35 字左右的空壳；KTP700 的技术数据要改用 `mall.industry.siemens.com/goos/catalog/Pages/mmpdata.ashx?lang=zh&MLFB1=...`，这是静态可读的。
2. **官网页面可能超时但已渲染**：ego-browser 打开 siemens.com 产品页时 `goto` 15s 超时，但 `document.readyState=interactive`，直接 `page.evaluate()` 可取正文；不要重复 `goto`。
3. **证据短语要与页面实际用词一致**：S7-200 SMART 页面写的是 `MicroWIN`，最初按旧印象写 `Micro/WIN SMART`，校验报缺失。先看抓取缓存 `.runtime/competitor/raw/.../*.txt` 再定短语。
4. **生命周期信息不在产品页**：V90 的 PM400 停产公告来自商城产品页（工业商城 → Product Lifecycle），官网产品页只写规格；这类字段放在 `lifecycle` 并标 `verified_by: browser` + `fetch: false`。
5. **功率范围可能只在 PDF 样本里**：G120X 官网产品页没写功率范围，0.75–630kW 来自官方技术样本 PDF；`sources` 里把 PDF 标 `fetch: false` 并在 `specs` 注明来源。
6. **纯参数替换会漏掉协议/安全差异**：G120C 的 STO 集成，MD520 的 STO 是选配；SV660N 是 EtherCAT，而 V90 PN 是 PROFINET。替换方案必须先核接口/选配/功率段，再谈价格。
7. **同一系列多接口形态**：SV660 系列同时有脉冲/EtherCAT/PROFINET 等形态，产品目录里的型号名不带 PN 后缀，不代表系列不支持；写结论时落到「按型号表核对具体接口」。
8. **汇川侧数据也要有出处**：功率段、轴数、STO 等来自入库手册切片，报告里要标手册名与页码；不要把网页宣传语当规格。
9. **图片 CDN 的 TLS 指纹问题**：`images.sw.cdn.siemens.com` 对 Python/curl/Chromium 直连时常报 TLS 错误；同一资源路径改写到 `assets.new.siemens.com` 可稳定下载。另外 `&amp;` 先 HTML 反转义再跑图片 URL 正则，否则会把后面 JSON 片段拼进 URL。
10. **前端不是装饰**：技能加载要有可操作入口（开关、命中状态、正文预览），每轮 token 账本要落到 SSE 事件（`kind=ledger`）并随会话持久化，否则“渐进式披露/上下文账本”在界面上看不见。
