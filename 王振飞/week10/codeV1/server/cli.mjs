import { createInterface } from 'node:readline/promises';
import { config } from './config.mjs';
import { runAgent, validateMessages } from './agent.mjs';

const history = [];
async function ask(question) {
  const controller = new AbortController();
  const stop = () => controller.abort();
  process.once('SIGINT', stop);
  try {
    const context = history.slice(-10);
    while (context.reduce((size, item) => size + item.content.length, question.slice(0, 4000).length) > 35000) context.splice(0, 2);
    const result = await runAgent({
      messages: validateMessages([...context, { role: 'user', content: question.slice(0, 4000) }]), config, signal: controller.signal,
      emit: event => {
        if (event.type === 'trace' && event.event.status !== 'running') {
          const trace = event.event;
          console.log(`[${trace.phase.toUpperCase()} / step ${trace.step}] ${trace.title}${trace.detail ? '\n  ' + trace.detail : ''}`);
        }
      },
    });
    console.log(`\n${result.answer}\n`);
    console.log('状态：', result.status, '统计：', JSON.stringify(result.stats));
    if (['completed', 'limited'].includes(result.status)) history.push({ role: 'user', content: question.slice(0, 4000) }, { role: 'assistant', content: result.answer.slice(0, 8000) });
  } finally { process.removeListener('SIGINT', stop); }
}
const question = process.argv.slice(2).join(' ').trim();
if (question) await ask(question);
else {
  const readline = createInterface({ input: process.stdin, output: process.stdout });
  console.log('寻知 ReAct Agent；输入 /exit 退出，/new 清空上下文。');
  try {
    while (true) {
      const input = (await readline.question('\n你：')).trim();
      if (input === '/exit') break;
      if (input === '/new') { history.length = 0; continue; }
      if (input) await ask(input);
    }
  } finally { readline.close(); }
}
