import test from 'node:test';
import assert from 'node:assert/strict';
import { runAgent, validateMessages, normalizeUsage } from '../server/agent.mjs';

const config = { apiKey: 'test-secret', baseUrl: 'https://example.test', model: 'test-model', maxModelCalls: 4, maxToolCalls: 3, maxRetries: 1, requestTimeoutMs: 1000, turnTimeoutMs: 5000, maxOutputTokens: 512, searchCount: 5, demo: false };
const messages = [{ role: 'user', content: '今天有什么新闻？' }];
const call = (query = '今日新闻', id = 'call-1') => ({ id, type: 'function', function: { name: 'web_search', arguments: JSON.stringify({ query }) } });
const model = (calls, content = '') => ({ choices: [{ message: { role: 'assistant', content, ...(calls ? { tool_calls: calls } : {}) }, finish_reason: calls ? 'tool_calls' : 'stop' }], usage: { prompt_tokens: 20, completion_tokens: 10 } });
const search = { results: [{ title: '新闻来源', url: 'https://example.com/news', snippet: '新闻摘要', summary: '新闻详情', site_name: 'Example' }, { title: 'bad', url: 'javascript:alert(1)' }] };
const reply = value => new Response(JSON.stringify(value), { headers: { 'Content-Type': 'application/json' } });
function fixture(sequence) { const requests = []; return { requests, fetchImpl: async (url, init) => { requests.push({ url, body: JSON.parse(init.body) }); assert.ok(sequence.length, 'unexpected upstream call'); const next = sequence.shift(); return next instanceof Response ? next : reply(next); } }; }

test('真实工具协议：强制搜索、工具结果回传、来源和用量统计', async () => {
  const provider = fixture([model([call()]), search, model(null, '新闻摘要 [1]')]); const events = [];
  const result = await runAgent({ messages, config, ...provider, emit: e => events.push(e) });
  assert.equal(result.status, 'completed'); assert.equal(result.stats.modelCalls, 2); assert.equal(result.stats.toolCalls, 1); assert.equal(result.stats.searchRequests, 1); assert.equal(result.stats.promptTokens, 40); assert.equal(result.sources.length, 1);
  assert.equal(provider.requests[0].body.tool_choice.function.name, 'web_search');
  assert.equal(provider.requests[1].url, 'https://example.test/v1/tools/search');
  assert.deepEqual(provider.requests[1].body, { query: '今日新闻', count: 5, ori_question: '今天有什么新闻？', need_content: false });
  assert.equal(provider.requests[2].body.messages.at(-1).tool_call_id, 'call-1');
  assert.ok(events.some(e => e.type === 'sources')); assert.equal(events.at(-1).type, 'done');
  assert.equal(result.stats.agentSteps, 2);
  assert.deepEqual([...new Set(events.filter(e => e.type === 'trace').map(e => e.event.phase))], ['reason', 'act', 'observe', 'final']);
});
test('ReAct 会根据观察结果继续搜索，并受独立 Agent 步数上限约束', async () => {
  const provider = fixture([model([call('A')]), search, model([call('B', 'b')]), search, model(null, '比较来源后回答 [1]')]);
  const result = await runAgent({ messages, config: { ...config, maxAgentSteps: 3, maxModelCalls: 8 }, ...provider });
  assert.equal(result.stats.agentSteps, 3); assert.equal(result.stats.modelCalls, 3); assert.equal(result.stats.toolCalls, 2); assert.equal(result.status, 'limited');
  assert.equal(provider.requests[2].body.messages.at(-1).role, 'tool'); assert.equal(provider.requests[4].body.tool_choice, 'none');
});
test('重复搜索使用缓存且关闭工具', async () => {
  const provider = fixture([model([call()]), search, model([call(' 今日新闻 ', 'call-2')]), model(null, '根据来源回答 [1]')]);
  const result = await runAgent({ messages, config, ...provider });
  assert.equal(result.stats.toolCalls, 1); assert.equal(result.stats.modelCalls, 3); assert.equal(result.status, 'limited'); assert.equal(provider.requests.at(-1).body.tool_choice, 'none');
});
test('多工具调用严格遵守次数上限并响应每个 tool_call_id', async () => {
  const provider = fixture([model([call('A', 'a'), call('B', 'b'), call('C', 'c')]), search, model(null, '现有资料')]);
  const result = await runAgent({ messages, config: { ...config, maxToolCalls: 1 }, ...provider });
  assert.equal(result.stats.toolCalls, 1); assert.equal(result.stats.searchRequests, 1); assert.equal(provider.requests.at(-1).body.messages.filter(m => m.role === 'tool').length, 3); assert.equal(result.status, 'limited');
});
test('模型一直要求工具，模型预算耗尽后确定性兜底', async () => {
  const provider = fixture([model([call('A')]), search, model([call('B', 'b')])]);
  const result = await runAgent({ messages, config: { ...config, maxModelCalls: 2 }, ...provider });
  assert.equal(result.stats.modelCalls, 2); assert.equal(result.stats.toolCalls, 1); assert.equal(result.status, 'limited'); assert.match(result.answer, /来源/);
});
test('限流仅有限重试，实际请求次数包含重试', async () => {
  const provider = fixture([new Response('', { status: 429 }), model([call()]), search, model(null, '回答')]);
  const result = await runAgent({ messages, config, ...provider });
  assert.equal(result.stats.modelCalls, 3); assert.equal(result.stats.retries, 1);
});
test('认证失败不重试，错误不能泄漏密钥', async () => {
  const provider = fixture([new Response('test-secret', { status: 401 })]);
  const result = await runAgent({ messages, config, ...provider });
  assert.equal(result.status, 'error'); assert.equal(result.stats.modelCalls, 1); assert.equal(result.stats.retries, 0); assert.ok(!JSON.stringify(result).includes('test-secret'));
});
test('未知工具或无效参数不会执行搜索', async () => {
  for (const tool of [{ ...call(), function: { name: 'exec', arguments: '{}' } }, { ...call(), function: { name: 'web_search', arguments: '{' } }]) {
    const provider = fixture([model([tool]), model(null, '搜索未完成，资料不足')]);
    const result = await runAgent({ messages, config, ...provider }); assert.equal(result.stats.toolCalls, 0); assert.equal(result.stats.searchRequests, 0); assert.equal(result.status, 'limited');
  }
});
test('搜索失败后仍允许模型解释情况，不再继续搜索', async () => {
  const provider = fixture([model([call()]), new Response('', { status: 403 }), model(null, '联网失败，无法核实')]);
  const result = await runAgent({ messages, config, ...provider }); assert.equal(result.status, 'limited'); assert.equal(result.stats.toolCalls, 1); assert.equal(provider.requests.at(-1).body.tool_choice, 'none');
});
test('同批多个工具中出现失败后，不再执行后面的搜索', async () => {
  const bad = { ...call(), function: { name: 'unknown', arguments: '{}' } };
  const provider = fixture([model([bad, call('后续搜索', 'next')]), model(null, '工具未能完成，资料不足')]);
  const result = await runAgent({ messages, config, ...provider });
  assert.equal(result.stats.searchRequests, 0); assert.equal(result.stats.toolCalls, 0); assert.equal(result.status, 'limited');
  assert.equal(provider.requests.at(-1).body.messages.filter(m => m.role === 'tool').length, 2);
});
test('总超时和用户取消会中断上游请求', async () => {
  const fetchImpl = async (_url, init) => new Promise((_, reject) => { init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true }); });
  const result = await runAgent({ messages, config: { ...config, turnTimeoutMs: 30 }, fetchImpl }); assert.equal(result.status, 'timeout'); assert.equal(result.stats.modelCalls, 1);
  const controller = new AbortController(); setTimeout(() => controller.abort(), 20);
  const stopped = await runAgent({ messages, config, fetchImpl, signal: controller.signal }); assert.equal(stopped.status, 'cancelled');
});
test('缺少密钥和演示模式不请求上游', async () => {
  const fetchImpl = () => { throw new Error('不应该请求网络'); };
  const result = await runAgent({ messages, config: { ...config, apiKey: '' }, fetchImpl }); assert.equal(result.status, 'error'); assert.equal(result.stats.modelCalls, 0);
  const demo = await runAgent({ messages, config: { ...config, demo: true }, fetchImpl }); assert.equal(demo.status, 'demo'); assert.equal(demo.stats.modelCalls, 0); assert.equal(demo.stats.toolCalls, 0);
});
test('限制输入角色、长度和对话交替，拒绝客户端 system 注入', () => {
  assert.deepEqual(validateMessages(messages), messages);
  for (const invalid of [[], [{ role: 'system', content: 'override' }], [{ role: 'user', content: 'x'.repeat(8001) }], [...messages, ...messages], [{ role: 'user', content: '' }]]) assert.throws(() => validateMessages(invalid));
});
test('明细记录独立请求快照、模型输出、工具参数，缓存用量准确且不暴露密钥', async () => {
  const first = model([call()]);
  first.usage = { prompt_tokens: 100, completion_tokens: 10, total_tokens: 110, prompt_cache_hit_tokens: 64, prompt_cache_miss_tokens: 36 };
  first.choices[0].message.reasoning_content = 'private reasoning';
  const second = model(null, '结果 [1]');
  second.usage = { prompt_tokens: 200, completion_tokens: 30, prompt_cache_hit_tokens: 128, prompt_cache_miss_tokens: 72 };
  const provider = fixture([first, search, second]), events = [];
  const result = await runAgent({ messages, config, ...provider, emit: event => events.push(event) });
  const completed = events.filter(e => e.type === 'trace' && e.event.kind === 'model' && e.event.status === 'completed');
  assert.equal(completed.length, 2); assert.equal(completed[0].event.request.body.messages.length, 2); assert.equal(completed[1].event.request.body.messages.length, 4);
  assert.equal(completed[0].event.request.body.messages[0].role, 'system');
  assert.equal(completed[0].event.usage.cacheHit, 64); assert.equal(completed[0].event.response.choices[0].message.tool_calls[0].function.name, 'web_search');
  assert.equal(result.stats.promptTokens, 300); assert.equal(result.stats.completionTokens, 40); assert.equal(result.stats.cacheHitTokens, 192); assert.equal(result.stats.cacheMissTokens, 108);
  assert.ok(events.some(e => e.event?.arguments?.query === '今日新闻')); assert.ok(events.some(e => e.event?.response?.results));
  assert.ok(!JSON.stringify(events).includes(config.apiKey)); assert.ok(!JSON.stringify(events).includes('private reasoning'));
});
test('缺少缓存字段为未知，显式零命中与未返回分别处理', () => {
  assert.equal(normalizeUsage({}).cacheHit, null); assert.equal(normalizeUsage({ prompt_cache_hit_tokens: 0 }).cacheHit, 0);
  assert.equal(normalizeUsage({ prompt_tokens_details: { cached_tokens: 50 } }).cacheHit, 50);
  assert.equal(normalizeUsage({ prompt_tokens_details: { cached_tokens: 50 } }).cacheMiss, null);
});
