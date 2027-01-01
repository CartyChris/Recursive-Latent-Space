#!/usr/bin/env node
// Lets any MCP-capable model read the brain and add to it. The model's name is fixed by whoever starts this,
// is recorded for people, and is never shown to a model. Needs the harness running: npm start
//   node server/mcp.mjs --model "qwen3-8b" --provider "local"
import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os'; import readline from 'node:readline';
const arg = (n, d) => { const i = process.argv.indexOf(n); return i > 0 ? process.argv[i + 1] : d; };
const dir = arg('--data', path.join(os.homedir(), '.recursive-latent-space')), base = `http://127.0.0.1:${arg('--port', '7420')}`, model = arg('--model'), provider = arg('--provider', 'unknown');
if (!model) { console.error('Say which model this is: --model NAME --provider NAME'); process.exit(1); }
const str = d => ({ type: 'string', description: d });
const TOOLS = [
  { name: 'brain_search', description: 'Look up what the store holds on a subject. Each entry says whether it is held true, held false or open, and on what evidence. Authors are hidden on purpose.', inputSchema: { type: 'object', properties: { query: str('Words to look for'), settledOnly: { type: 'boolean' }, limit: { type: 'number' } }, required: ['query'] } },
  { name: 'brain_propose', description: 'Add one factual claim, with quotes from outside sources for or against it. Your own opinion, a policy or a moral view carries no weight. A person checks each source before it counts.', inputSchema: { type: 'object', properties: { claim: str('One sentence that is either true or false'), scope: str('When or where it holds, if that matters'), confidence: { type: 'number', description: '0 to 1' }, evidence: { type: 'array', items: { type: 'object', properties: { stance: { enum: ['supports', 'against'] }, kind: { enum: ['experiment', 'measurement', 'primary_record', 'independent_report'] }, quote: str('Exact words from the source'), url: str('Where they stand'), observedOn: str('YYYY-MM-DD') }, required: ['stance', 'kind', 'quote', 'url'] } } }, required: ['claim'] } },
];
const call = async (p, body) => { const key = JSON.parse(fs.readFileSync(path.join(dir, 'keys.json'), 'utf8')).models; const r = await fetch(base + p, { method: 'POST', headers: { 'content-type': 'application/json', authorization: 'Bearer ' + key, 'x-model': encodeURIComponent(model), 'x-provider': encodeURIComponent(provider) }, body: JSON.stringify(body) }); const j = await r.json(); if (!r.ok) throw Error(j.error); return j; };
const out = m => process.stdout.write(JSON.stringify({ jsonrpc: '2.0', ...m }) + '\n');
readline.createInterface({ input: process.stdin }).on('line', async line => {
  let m; try { m = JSON.parse(line); } catch { return; } if (m.id === undefined) return;
  try {
    if (m.method === 'initialize') out({ id: m.id, result: { protocolVersion: m.params?.protocolVersion || '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: 'recursive-latent-space', version: '0.1.0' } } });
    else if (m.method === 'ping') out({ id: m.id, result: {} });
    else if (m.method === 'tools/list') out({ id: m.id, result: { tools: TOOLS } });
    else if (m.method === 'tools/call') { const a = m.params.arguments || {}, r = m.params.name === 'brain_search' ? await call('/v1/search', a) : m.params.name === 'brain_propose' ? await call('/v1/propose', a) : null; if (!r) throw Error('Unknown tool'); out({ id: m.id, result: { content: [{ type: 'text', text: JSON.stringify(r, null, 1) }] } }); }
    else out({ id: m.id, error: { code: -32601, message: 'Unknown method' } });
  } catch (e) { if (m.method === 'tools/call') out({ id: m.id, result: { isError: true, content: [{ type: 'text', text: e.cause?.code === 'ECONNREFUSED' ? 'The harness isn’t running. Start it with npm start.' : e.message }] } }); else out({ id: m.id, error: { code: -32000, message: e.message } }); }
});
