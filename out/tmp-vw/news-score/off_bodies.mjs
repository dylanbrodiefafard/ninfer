// Turn pi message histories (stdin, {name: {messages, selected}}) into the Chat Completions messages
// and tools that pi sent (stdout), with pi's own converters. Offline: fetch is stubbed.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const install =
  '/home/battlefront/.pi/agent/install/releases/1.10.0/node_modules/@earendil-works';
const load = (pkg, name) => import(pathToFileURL(path.join(install, pkg, 'dist', name + '.js')));
const { convertToLlm } = await load('pi-coding-agent', 'core/messages');
const { stream } = await load('pi-ai', 'api/openai-completions');

const out = {};
for (const [name, item] of Object.entries(JSON.parse(fs.readFileSync(0, 'utf8')))) {
  const model = {
    ...item.selected, id: item.selected.model, baseUrl: 'http://127.0.0.1:1', reasoning: true,
    input: ['text'], maxTokens: 8192, contextWindow: 262144,
    compat: { maxTokensField: 'max_tokens', supportsStore: false, supportsDeveloperRole: false,
      supportsReasoningEffort: false, thinkingFormat: 'qwen' },
  };
  let body;
  await stream(model, { messages: convertToLlm(item.messages) }, {
    apiKey: 'offline', maxTokens: 8192,
    fetch: async (_url, options) => {
      body = JSON.parse(options.body);
      return new Response(null, { status: 400 });
    },
  }).result();
  if (!body) throw Error(`${name}: pi built no request`);
  const flat = (m) => Array.isArray(m.content)
    ? { ...m, content: m.content.map((part) => part.text).join('') } : m;
  out[name] = { messages: body.messages.map(flat), tools: body.tools };
}
fs.writeFileSync(1, JSON.stringify(out));
