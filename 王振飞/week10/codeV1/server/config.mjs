import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
const envPath = fileURLToPath(new URL('../.env', import.meta.url));
if (existsSync(envPath)) process.loadEnvFile(envPath);
function integer(name, fallback, min, max) {
  const value = Number(process.env[name] ?? fallback);
  if (!Number.isInteger(value) || value < min || value > max) throw new Error(`${name} 必须为 ${min}～${max} 的整数`);
  return value;
}
export const config = {
  apiKey: process.env.DEEPSEEK_API_KEY || '',
  baseUrl: (process.env.DEEPSEEK_BASE_URL || 'https://api.deepseek.com').replace(/\/$/, ''),
  model: process.env.DEEPSEEK_MODEL || 'deepseek-flash',
  port: integer('PORT', 3001, 1, 65535), host: process.env.HOST || '127.0.0.1',
  maxModelCalls: integer('MAX_MODEL_CALLS', 4, 2, 10),
  maxAgentSteps: integer('MAX_AGENT_STEPS', 4, 2, 10),
  maxToolCalls: integer('MAX_TOOL_CALLS', 3, 1, 10),
  maxRetries: integer('MAX_RETRIES', 1, 0, 2),
  requestTimeoutMs: integer('REQUEST_TIMEOUT_MS', 30000, 100, 120000),
  turnTimeoutMs: integer('TURN_TIMEOUT_MS', 90000, 100, 300000),
  maxOutputTokens: integer('MAX_OUTPUT_TOKENS', 2048, 128, 8192),
  searchCount: integer('SEARCH_COUNT', 5, 1, 10),
  maxConcurrentTurns: integer('MAX_CONCURRENT_TURNS', 4, 1, 20),
  accessToken: process.env.APP_ACCESS_TOKEN || '', demo: process.env.DEMO_MODE === 'true',
};
if (!['http:', 'https:'].includes(new URL(config.baseUrl).protocol)) throw new Error('DEEPSEEK_BASE_URL 必须为 HTTP(S) 地址');
