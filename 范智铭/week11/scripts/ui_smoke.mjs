#!/usr/bin/env node
/**
 * 可选的浏览器端到端冒烟测试（week11：技能渐进式披露 + 每日新闻）。
 *
 * 用法（先在 week11 目录启动真实服务 python server.py）：
 *   node scripts/ui_smoke.mjs http://127.0.0.1:8000/ outputs/figures/web-ui-live.png
 *
 * 它用本机 Chrome/Edge 的 headless + CDP 打开页面，默认点击第一个示例问题
 * （「今天有什么新闻？」），等待 Agent 运行完成，断言页面渲染出：
 *   - 技能索引（.step.skill-index）、规则命中（.step.skill-match）、技能加载（.step.skill-load）
 *   - 完成的 run（.run.done）且没有错误 run（.run.error）
 *   - 非空且足够长的最终回答（>= 200 字）
 * 并保存整条 run 的截图。只依赖 Node 22 自带的 fetch / WebSocket，不需要安装 Playwright。
 *
 * 可选环境变量：
 *   UI_SMOKE_PROMPT=...          覆盖默认示例问题（不点击第一个 .example，改为直接输入提交）
 *   UI_SMOKE_ALLOW_NO_SKILL=1    放宽技能步骤断言（例如临时排查后端未注册技能时）
 *   BROWSER_PATH=...             指定 Chrome/Edge 可执行文件
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';

const url = process.argv[2] || 'http://127.0.0.1:8000/';
const outFile = path.resolve(process.argv[3] || 'outputs/figures/web-ui-live.png');
const allowNoSkill = process.env.UI_SMOKE_ALLOW_NO_SKILL === '1';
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

let cleanedUp = false;
const cleanup = () => {
  if (cleanedUp) return;
  cleanedUp = true;
  try {
    // Windows 上 child.kill() 只结束主进程，headless 的渲染/工具子进程会残留；
    // 先用 taskkill /T 结束进程树，再按本次唯一的 --user-data-dir 清理漏网的 Edge/Chrome 子进程。
    if (process.platform === 'win32' && child.pid) {
      spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
      try {
        const image = path.basename(browser).replace(/'/g, "''");
        const profileGlob = profile.replace(/'/g, "''");
        spawnSync(
          'powershell',
          [
            '-NoProfile', '-NonInteractive', '-Command',
            `Get-CimInstance Win32_Process -Filter "Name='${image}'" | Where-Object { $_.CommandLine -like '*${profileGlob}*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }`,
          ],
          { stdio: 'ignore', timeout: 8000 }
        );
      } catch { /* ignore */ }
    } else {
      child.kill();
    }
  } catch { /* ignore */ }
  try { rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); } catch { /* ignore */ }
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

async function setViewport(height) {
  await send('Emulation.setDeviceMetricsOverride', {
    width: 1440,
    height,
    deviceScaleFactor: 1,
    mobile: false,
  });
}

await send('Page.enable');
await send('Runtime.enable');
await setViewport(2400);
await send('Page.navigate', { url });
await waitFor("document.readyState === 'complete'", 10000);
await waitFor("document.getElementById('modeBadge') && !document.getElementById('modeBadge').textContent.includes('加载中')", 15000);

const before = JSON.parse(await evaluate(`JSON.stringify({
  mode: document.getElementById('modeBadge').textContent,
  exampleCount: document.querySelectorAll('.example').length,
  firstExample: (document.querySelector('.example') || {}).textContent || '',
  skillName: (document.getElementById('skillName') || {}).textContent || '',
})`));
if (before.exampleCount < 1) throw new Error('示例问题按钮没有渲染');
if (!before.mode.includes('火山方舟')) {
  throw new Error('运行模式没有渲染为 live（火山方舟 API）: ' + before.mode);
}

// 默认点击第一个示例问题（今天有什么新闻？），完整走完一次 Agent Loop。
const prompt = process.env.UI_SMOKE_PROMPT;
if (prompt) {
  await evaluate(`(() => {
    const input = document.getElementById('input');
    input.value = ${JSON.stringify(prompt)};
    input.dispatchEvent(new Event('input', { bubbles: true }));
    document.getElementById('composer').requestSubmit();
  })()`);
} else {
  if (!before.firstExample.includes('今天有什么新闻')) {
    throw new Error('第一个示例问题应为「今天有什么新闻？」，实际为: ' + before.firstExample.trim());
  }
  await evaluate(`document.querySelector('.example').click()`);
}

// 真实模型 + 新闻抓取可能较慢：完成等待放宽到 240000ms。
await waitFor("document.querySelectorAll('.run.done, .run.error').length >= 1", 240000);
await waitFor("document.getElementById('statusText').textContent === '空闲'", 30000);
await waitFor("document.querySelectorAll('.step').length >= 4", 30000);

const info = JSON.parse(await evaluate(`JSON.stringify({
  mode: document.getElementById('modeBadge').textContent,
  status: document.getElementById('statusText').textContent,
  steps: document.querySelectorAll('.step').length,
  skillIndexSteps: document.querySelectorAll('.step.skill-index').length,
  skillMatchSteps: document.querySelectorAll('.step.skill-match').length,
  skillLoadSteps: document.querySelectorAll('.step.skill-load').length,
  runs: document.querySelectorAll('.run.done').length,
  errorRuns: document.querySelectorAll('.run.error').length,
  answer: (document.querySelector('.run.done .answer') || {}).textContent || '',
  skillName: (document.getElementById('skillName') || {}).textContent || '',
  skillLoadMeta: Array.from(document.querySelectorAll('.step.skill-load .step-meta')).map((el) => el.textContent),
})`));
info.skillSteps = info.skillIndexSteps + info.skillMatchSteps + info.skillLoadSteps;
const answerChars = info.answer.trim().length;

if (info.runs < 1) throw new Error('没有完成的 run');
if (info.errorRuns > 0) throw new Error('页面出现错误 run: ' + info.errorRuns + ' 个');
if (info.steps < 4) throw new Error('步骤卡片不足: ' + info.steps);
if (!allowNoSkill) {
  if (info.skillIndexSteps < 1) throw new Error('缺少技能索引步骤（.step.skill-index）');
  if (info.skillMatchSteps < 1) throw new Error('缺少技能命中步骤（.step.skill-match）');
  if (info.skillLoadSteps < 1) throw new Error('缺少技能加载步骤（.step.skill-load）');
  if (!info.skillName.trim() || info.skillName.includes('未加载')) {
    throw new Error('侧栏技能行未显示技能: ' + info.skillName);
  }
}
if (answerChars < 200) throw new Error('最终回答不足 200 字: ' + answerChars);

// 截图前把 1440 宽的视口拉高到能装下整条 run：.chat 是内部滚动容器，
// 默认 2400 高度下技能索引卡片可能在上方、被滚出截图。
let shotHeight = 2400;
for (let i = 0; i < 4; i += 1) {
  const layout = JSON.parse(await evaluate(`JSON.stringify({
    chatScroll: document.getElementById('chat').scrollHeight,
    chatClient: document.getElementById('chat').clientHeight,
  })`));
  if (layout.chatScroll <= layout.chatClient + 2) break;
  const nextHeight = Math.min(9000, shotHeight + (layout.chatScroll - layout.chatClient) + 60);
  if (nextHeight <= shotHeight) break;
  shotHeight = nextHeight;
  await setViewport(shotHeight);
  await sleep(250);
}
await evaluate(`(() => {
  const chat = document.getElementById('chat');
  chat.scrollTop = 0;
  window.scrollTo(0, 0);
  return true;
})()`);
await sleep(250);

mkdirSync(path.dirname(outFile), { recursive: true });
const screenshot = await send('Page.captureScreenshot', { format: 'png' });
writeFileSync(outFile, Buffer.from(screenshot.data, 'base64'));

console.log(JSON.stringify({
  ok: true,
  mode: info.mode,
  status: info.status,
  steps: info.steps,
  skillSteps: info.skillSteps,
  skillIndexSteps: info.skillIndexSteps,
  skillMatchSteps: info.skillMatchSteps,
  skillLoadSteps: info.skillLoadSteps,
  runs: info.runs,
  errorRuns: info.errorRuns,
  skillName: info.skillName,
  skillLoadMeta: info.skillLoadMeta,
  answer_chars: answerChars,
  screenshot: outFile,
  screenshot_height: shotHeight,
}, null, 2));

socket.close();
cleanup();
process.exit(0);
