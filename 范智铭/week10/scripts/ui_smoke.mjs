#!/usr/bin/env node
/**
 * 可选的浏览器端到端冒烟测试。
 *
 * 用法（先启动 python server.py --demo）：
 *   node scripts/ui_smoke.mjs http://127.0.0.1:8765/ outputs/figures/web-ui.png
 *
 * 它用本机 Chrome/Edge 的 headless + CDP 打开页面，点击一个示例问题，
 * 等待 Agent 运行完成，断言事件步骤与来源卡片都渲染出来，并保存截图。
 * 只依赖 Node 22 自带的 fetch / WebSocket，不需要安装 Playwright。
 */
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';

const url = process.argv[2] || 'http://127.0.0.1:8000/';
const outFile = path.resolve(process.argv[3] || 'outputs/figures/web-ui.png');
const allowNoSources = process.env.UI_SMOKE_ALLOW_NO_SOURCES === '1';
const browserCandidates = [
  process.env.BROWSER_PATH,
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
].filter(Boolean);
const browser = browserCandidates.find((candidate) => existsSync(candidate));
if (!browser) {
  console.error('找不到浏览器，请设置 BROWSER_PATH 环境变量。');
  process.exit(1);
}

const port = 9300 + Math.floor(Math.random() * 400);
const profile = path.join(tmpdir(), `mini-harness-ui-${process.pid}-${Date.now()}`);
const child = spawn(
  browser,
  [
    '--headless=new',
    '--disable-gpu',
    '--no-sandbox',
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${profile}`,
    '--window-size=1440,2400',
    'about:blank',
  ],
  { stdio: 'ignore' }
);

const cleanup = () => {
  try { child.kill(); } catch { /* ignore */ }
  try { rmSync(profile, { recursive: true, force: true }); } catch { /* ignore */ }
};
process.on('exit', cleanup);

async function waitForDebugEndpoint() {
  for (let i = 0; i < 100; i += 1) {
    try {
      const response = await fetch(`http://127.0.0.1:${port}/json/list`);
      const list = await response.json();
      const page = list.find((item) => item.type === 'page');
      if (page) return page;
    } catch { /* browser not ready */ }
    await sleep(100);
  }
  throw new Error('等待浏览器调试端口超时');
}

const page = await waitForDebugEndpoint();
const socket = new WebSocket(page.webSocketDebuggerUrl);
let messageId = 0;
const pending = new Map();

socket.addEventListener('message', (event) => {
  const message = JSON.parse(String(event.data));
  if (message.id && pending.has(message.id)) {
    const { resolve, reject } = pending.get(message.id);
    pending.delete(message.id);
    if (message.error) reject(new Error(JSON.stringify(message.error)));
    else resolve(message.result);
  }
});

await new Promise((resolve, reject) => {
  socket.addEventListener('open', resolve, { once: true });
  socket.addEventListener('error', () => reject(new Error('CDP WebSocket 打开失败')), { once: true });
});

function send(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++messageId;
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
}

async function evaluate(expression) {
  const result = await send('Runtime.evaluate', {
    expression,
    returnByValue: true,
    awaitPromise: true,
  });
  if (result.exceptionDetails) {
    throw new Error(result.exceptionDetails.text || '页面脚本异常');
  }
  return result.result.value;
}

async function waitFor(expression, timeoutMs = 15000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    if (await evaluate(`Boolean(${expression})`)) return;
    await sleep(100);
  }
  throw new Error(`等待页面条件超时: ${expression}`);
}

await send('Page.enable');
await send('Runtime.enable');
await send('Emulation.setDeviceMetricsOverride', {
  width: 1440,
  height: 2400,
  deviceScaleFactor: 1,
  mobile: false,
});
await send('Page.navigate', { url });
await waitFor("document.readyState === 'complete'", 10000);
await waitFor("document.getElementById('modeBadge') && !document.getElementById('modeBadge').textContent.includes('加载中')", 10000);

const before = await evaluate(`JSON.stringify({
  mode: document.getElementById('modeBadge').textContent,
  exampleCount: document.querySelectorAll('.example').length,
})`);
const parsedBefore = JSON.parse(before);
if (parsedBefore.exampleCount < 1) throw new Error('示例问题按钮没有渲染');
if (!parsedBefore.mode.includes('演示') && !parsedBefore.mode.includes('火山方舟')) {
  throw new Error('运行模式没有渲染: ' + parsedBefore.mode);
}

// 点击第一个示例问题，完整走完一次 Agent Loop。
const prompt = process.env.UI_SMOKE_PROMPT;
if (prompt) {
  await evaluate(`(() => {
    const input = document.getElementById('input');
    input.value = ${JSON.stringify(prompt)};
    input.dispatchEvent(new Event('input', { bubbles: true }));
    document.getElementById('composer').requestSubmit();
  })()`);
} else {
  await evaluate(`document.querySelector('.example').click()`);
}
await waitFor("document.querySelectorAll('.run.done, .run.error').length >= 1", 120000);
await waitFor("document.getElementById('statusText').textContent === '空闲'", 30000);
await waitFor("document.querySelectorAll('.step').length >= 2", 30000);

const info = JSON.parse(await evaluate(`JSON.stringify({
  mode: document.getElementById('modeBadge').textContent,
  status: document.getElementById('statusText').textContent,
  steps: document.querySelectorAll('.step').length,
  sources: document.querySelectorAll('.source').length,
  runs: document.querySelectorAll('.run.done').length,
  errorRuns: document.querySelectorAll('.run.error').length,
  answer: (document.querySelector('.run.done .answer') || {}).textContent || '',
})`));

if (info.runs < 1) throw new Error('没有完成的 run');
if (info.errorRuns > 0) throw new Error('页面出现错误 run');
if (info.steps < 2) throw new Error('步骤卡片不足: ' + info.steps);
if (!allowNoSources && info.sources < 1) throw new Error('来源卡片没有渲染');
if (!info.answer.trim()) throw new Error('最终回答为空');

mkdirSync(path.dirname(outFile), { recursive: true });
const screenshot = await send('Page.captureScreenshot', { format: 'png' });
writeFileSync(outFile, Buffer.from(screenshot.data, 'base64'));

console.log(JSON.stringify({
  ok: true,
  mode: info.mode,
  status: info.status,
  steps: info.steps,
  sources: info.sources,
  answer_chars: info.answer.trim().length,
  screenshot: outFile,
}, null, 2));

socket.close();
cleanup();
process.exit(0);
