import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { resolve, extname, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { timingSafeEqual } from 'node:crypto';
import { config } from './config.mjs';
import { runAgent, validateMessages } from './agent.mjs';

const dist = fileURLToPath(new URL('../dist', import.meta.url));
const mime = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.ico': 'image/x-icon' };
let active = 0;
const rates = new Map();
function json(res, status, value) { res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' }); res.end(JSON.stringify(value)); }
function authorized(req) {
  if (!config.accessToken) return true;
  const actual = Buffer.from(req.headers.authorization || ''), expected = Buffer.from(`Bearer ${config.accessToken}`);
  return actual.length === expected.length && timingSafeEqual(actual, expected);
}
async function body(req) {
  const chunks = []; let size = 0;
  for await (const chunk of req) { size += chunk.length; if (size > 256000) throw new Error('请求体过大'); chunks.push(chunk); }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}
export const server = createServer(async (req, res) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'");
  const pathname = new URL(req.url, 'http://localhost').pathname;
  if (pathname === '/api/health' && req.method === 'GET') return json(res, 200, { configured: Boolean(config.apiKey) || config.demo, demo: config.demo, authRequired: Boolean(config.accessToken), model: config.model, limits: { steps: config.maxAgentSteps, model: config.maxModelCalls, tool: config.maxToolCalls, timeoutMs: config.turnTimeoutMs } });
  if (pathname === '/api/chat' && req.method === 'POST') {
    if (!authorized(req)) return json(res, 401, { error: '请填写正确的访问口令' });
    if (!req.headers['content-type']?.startsWith('application/json')) return json(res, 415, { error: '请使用 JSON 请求' });
    const origin = req.headers.origin;
    if (origin) {
      try { if (new URL(origin).host !== req.headers.host) return json(res, 403, { error: '不允许跨站请求' }); }
      catch { return json(res, 403, { error: '请求来源无效' }); }
    }
    const now = Date.now(), address = req.socket.remoteAddress;
    for (const [key, record] of rates) if (now - record.start > 60000) rates.delete(key);
    const record = rates.get(address) || { start: now, count: 0 }; record.count++; rates.set(address, record);
    if (record.count > 20) return json(res, 429, { error: '请求过于频繁，请一分钟后重试' });
    if (active >= config.maxConcurrentTurns) return json(res, 429, { error: '服务忙，请稍后重试' });
    let messages;
    try { messages = validateMessages((await body(req)).messages); } catch (error) { return json(res, 400, { error: error.message }); }
    active++;
    const controller = new AbortController();
    res.on('close', () => controller.abort());
    res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8', 'X-Accel-Buffering': 'no' });
    res.flushHeaders();
    const heartbeat = setInterval(() => { if (!res.destroyed) res.write('\n'); }, 10000);
    try {
      await runAgent({ messages, config, signal: controller.signal, emit: event => { if (!res.destroyed) res.write(JSON.stringify(event) + '\n'); } });
    } catch { if (!res.destroyed) res.write(JSON.stringify({ type: 'error', error: '服务内部异常，请稍后重试' }) + '\n'); }
    finally { clearInterval(heartbeat); active--; res.end(); }
    return;
  }
  if (pathname.startsWith('/api/')) return json(res, 404, { error: '接口不存在' });
  if (!['GET', 'HEAD'].includes(req.method)) return json(res, 405, { error: '不支持的请求方法' });
  try {
    const path = resolve(dist, '.' + decodeURIComponent(pathname));
    if (path !== dist && !path.startsWith(dist + sep)) return json(res, 403, { error: '路径无效' });
    let target = path;
    try { if (!(await stat(target)).isFile()) target = resolve(dist, 'index.html'); } catch { target = resolve(dist, 'index.html'); }
    const data = await readFile(target);
    res.writeHead(200, { 'Content-Type': mime[extname(target)] || 'application/octet-stream' }); res.end(req.method === 'HEAD' ? undefined : data);
  } catch { json(res, 404, { error: '页面尚未构建，请先运行 npm run build，开发时访问 Vite 页面' }); }
});
server.requestTimeout = 15000;
server.listen(config.port, config.host, () => console.log(`寻知服务：http://${config.host}:${config.port}（${config.demo ? '离线演示' : config.apiKey ? '已配置 API Key' : '尚未配置 API Key'}）`));
