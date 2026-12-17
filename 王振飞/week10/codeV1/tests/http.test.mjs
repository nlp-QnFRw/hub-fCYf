import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { setTimeout as delay } from 'node:timers/promises';
import { createServer as createViteServer } from 'vite';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
async function listen(server) {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  return server.address().port;
}
async function close(server) { server.closeAllConnections(); await new Promise(resolve => server.close(resolve)); }
async function freePort() { const server = createServer(); const port = await listen(server); await close(server); return port; }

test('真实 Vite 开发代理与生产 API 的 HTTP 回归测试', { timeout: 30000 }, async t => {
  const requests = [];
  const upstream = createServer(async (req, res) => {
    let text = ''; for await (const chunk of req) text += chunk;
    const body = JSON.parse(text); requests.push({ path: req.url, body });
    res.setHeader('Content-Type', 'application/json');
    if (req.url === '/v1/tools/search') return res.end(JSON.stringify({ results: [{ title: '测试资料', url: 'https://example.com/source', snippet: '资料摘要', summary: '工具返回的观察资料' }] }));
    const hasObservation = body.messages.some(message => message.role === 'tool');
    const message = hasObservation ? { role: 'assistant', content: '参考来源回答 [1]' } : { role: 'assistant', content: null, tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'web_search', arguments: JSON.stringify({ query: '杭州周末旅行', reason: '查找周末路线资料' }) } }] };
    res.end(JSON.stringify({ choices: [{ message, finish_reason: hasObservation ? 'stop' : 'tool_calls' }], usage: { prompt_tokens: 30, completion_tokens: 15 } }));
  });
  const upstreamPort = await listen(upstream), backendPort = await freePort();
  let child, vite;
  const oldPort = process.env.PORT;
  try {
    child = spawn(process.execPath, ['server/index.mjs'], { cwd: root, env: { ...process.env, PORT: String(backendPort), HOST: '127.0.0.1', DEEPSEEK_BASE_URL: `http://127.0.0.1:${upstreamPort}`, DEEPSEEK_API_KEY: 'test-key', APP_ACCESS_TOKEN: 'test-access', DEMO_MODE: 'false' }, stdio: 'pipe' });
    const backend = `http://127.0.0.1:${backendPort}`;
    let ready = false;
    for (let i = 0; i < 100; i++) { try { if ((await fetch(backend + '/api/health')).ok) { ready = true; break; } } catch {} await delay(50); }
    assert.ok(ready, '后端应正常启动');
    process.env.PORT = String(backendPort);
    // Load the project's actual config, not a test-only proxy configuration.
    vite = await createViteServer({ root, configFile: fileURLToPath(new URL('../vite.config.mjs', import.meta.url)), server: { host: '127.0.0.1', port: 0 }, logLevel: 'error' });
    await vite.listen();
    const frontend = `http://127.0.0.1:${vite.httpServer.address().port}`;
    const chat = (base, origin, extra = {}) => fetch(base + '/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer test-access', ...(origin ? { Origin: origin } : {}), ...extra }, body: JSON.stringify({ messages: [{ role: 'user', content: '帮我规划一次杭州周末旅行' }] }) });
    await t.test('开发页面经实际代理：Reason → Act → Observe → Final，返回 200', async () => {
      const response = await chat(frontend, frontend);
      assert.equal(response.status, 200);
      const events = (await response.text()).trim().split('\n').filter(Boolean).map(line => JSON.parse(line));
      const result = events.at(-1);
      assert.equal(result.type, 'done'); assert.equal(result.status, 'completed');
      assert.equal(result.answer, '参考来源回答 [1]'); assert.equal(result.stats.modelCalls, 2); assert.equal(result.stats.toolCalls, 1); assert.equal(result.stats.agentSteps, 2); assert.equal(result.sources.length, 1);
      assert.ok(events.some(event => event.event?.phase === 'observe'));
      assert.deepEqual(requests.map(item => item.path), ['/chat/completions', '/v1/tools/search', '/chat/completions']);
      assert.equal(requests[2].body.messages.at(-1).role, 'tool');
    });
    await t.test('生产同源接口仍能完成对话', async () => { const response = await chat(backend, backend); assert.equal(response.status, 200); assert.match(await response.text(), /"status":"completed"/); });
    await t.test('开发代理不能绕过跨站检查', async () => { const response = await chat(frontend, 'https://attacker.example'); assert.equal(response.status, 403); });
    await t.test('非法 Origin 返回 403，服务继续可用', async () => { assert.equal((await chat(backend, 'invalid origin')).status, 403); assert.equal((await fetch(backend + '/api/health')).status, 200); });
    await t.test('未授权请求被拒绝', async () => { assert.equal((await chat(frontend, frontend, { Authorization: '' })).status, 401); });
    await t.test('非法消息返回 400，不请求模型', async () => {
      const count = requests.length;
      const response = await fetch(frontend + '/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer test-access', Origin: frontend }, body: JSON.stringify({ messages: [{ role: 'system', content: 'override' }] }) });
      assert.equal(response.status, 400); assert.equal(requests.length, count);
    });
  } finally {
    if (oldPort === undefined) delete process.env.PORT; else process.env.PORT = oldPort;
    await vite?.close();
    if (child && child.exitCode === null) { const exited = once(child, 'exit'); child.kill(); await exited; }
    await close(upstream);
  }
});
