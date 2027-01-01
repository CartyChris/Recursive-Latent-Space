#!/usr/bin/env node
// The local harness: serves the app, keeps the brain on disk, and is the only door models come in through.
// No packages. Listens on this computer only unless started with --lan.
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os'; import crypto from 'node:crypto'; import { fileURLToPath } from 'node:url';
import { Brain, Refused, status } from '../app/core/brain.js'; import { blindView, blindClaim, briefing } from '../app/core/blind.js';

const APP = path.join(path.dirname(fileURLToPath(import.meta.url)), '../app');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml' };
const same = (a, b) => { a = Buffer.from(String(a || '')); b = Buffer.from(String(b)); return a.length === b.length && crypto.timingSafeEqual(a, b); };

export function openStore(dir) {
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 }); const file = path.join(dir, 'brain.jsonl'), kf = path.join(dir, 'keys.json');
  const log = fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) : [];
  const brain = new Brain(log);                                   // refuses to open a log that was changed
  if (!fs.existsSync(kf)) fs.writeFileSync(kf, JSON.stringify({ person: crypto.randomBytes(18).toString('base64url'), models: crypto.randomBytes(18).toString('base64url'), salt: crypto.randomBytes(12).toString('hex') }), { mode: 0o600 });
  let saved = brain.log.length;
  return { brain, keys: JSON.parse(fs.readFileSync(kf, 'utf8')), save() { if (brain.log.length > saved) { fs.appendFileSync(file, brain.log.slice(saved).map(e => JSON.stringify(e) + '\n').join('')); saved = brain.log.length; } } };
}

export function createServer({ dir, lan = false, engine = process.env.RLS_ENGINE || 'http://127.0.0.1:8765', describer = { url: process.env.RLS_MODEL_URL, model: process.env.RLS_MODEL, key: process.env.RLS_MODEL_KEY, provider: process.env.RLS_MODEL_PROVIDER } }) {
  const store = openStore(dir), { brain, keys } = store;
  const send = (res, code, body, type = 'application/json', extra = {}) => { res.writeHead(code, { 'content-type': type, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', 'referrer-policy': 'no-referrer', ...extra }); res.end(typeof body === 'string' || Buffer.isBuffer(body) ? body : JSON.stringify(body)); };
  const read = req => new Promise((ok, no) => { let n = 0; const a = []; req.on('data', c => { n += c.length; if (n > 2e6) { no(new Refused('That is too large.')); req.destroy(); } else a.push(c); }); req.on('end', () => { try { ok(a.length ? JSON.parse(Buffer.concat(a)) : {}); } catch { no(new Refused('That isn’t valid JSON.')); } }); req.on('error', no); });
  const person = req => same((req.headers.cookie || '').match(/(?:^|; )rls=([^;]+)/)?.[1], keys.person);

  const server = http.createServer(async (req, res) => {
    try {
      const u = new URL(req.url, 'http://x'), host = (req.headers.host || '').replace(/:\d+$/, '');
      // Stops other websites, and names pointed at this computer, from reaching the store through a browser.
      const local = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(host); if (!local && !(lan && /^(\d+\.){3}\d+$|\.local$/.test(host))) return send(res, 403, { error: 'This address isn’t allowed.' });
      if (req.headers.origin && new URL(req.headers.origin).host !== req.headers.host) return send(res, 403, { error: 'Another site tried to use the store.' });

      // ---- models: always recorded as models, always served the blind view -------------
      if (u.pathname.startsWith('/v1/')) {
        if (!same((req.headers.authorization || '').replace(/^Bearer /, ''), keys.models)) return send(res, 401, { error: 'Wrong key.' });
        const by = { kind: 'model', model: decodeURIComponent(req.headers['x-model'] || ''), provider: decodeURIComponent(req.headers['x-provider'] || '') }, b = await read(req);
        if (u.pathname === '/v1/search') return send(res, 200, { entries: blindView(brain, { query: b.query, limit: b.limit, settledOnly: !!b.settledOnly, salt: keys.salt }) });
        if (u.pathname === '/v1/briefing') return send(res, 200, { text: briefing(brain, { query: b.query, limit: b.limit || 12, salt: keys.salt }) });
        if (u.pathname === '/v1/propose') {
          const c = brain.addClaim({ text: b.claim, scope: b.scope, confidence: b.confidence }, by), notes = [];
          for (const e of (Array.isArray(b.evidence) ? b.evidence : []).slice(0, 8)) try { const r = brain.addEvidence({ claimId: c.id, stance: e.stance, kind: e.kind, excerpt: e.quote, source: { url: e.url }, observedOn: e.observedOn }, by); notes.push(r.note || 'Kept. It counts once a person has checked the source.'); } catch (x) { if (!(x instanceof Refused)) throw x; notes.push(x.message); }
          store.save(); return send(res, 200, { entry: blindClaim(c, keys.salt), notes });
        }
        return send(res, 404, { error: 'Not here.' });
      }
      // ---- the person's own browser -----------------------------------------------------
      if (u.pathname.startsWith('/api/')) {
        if (!person(req)) return send(res, 401, { error: 'Open the link that the harness printed when it started.' });
        if (u.pathname === '/api/log') return send(res, 200, { log: brain.log, describer: describer.url ? { model: describer.model, provider: describer.provider || 'local' } : null });
        const b = req.method === 'POST' ? await read(req) : {};
        if (u.pathname === '/api/do') {
          const ops = { addClaim: x => brain.addClaim(x, b.by), addEvidence: x => brain.addEvidence(x, b.by), verify: x => brain.verify(x.id, x, b.by), setAboutModel: x => brain.setAboutModel(x.id, x.on, b.by) };
          if (!Object.hasOwn(ops, b.op)) return send(res, 400, { error: 'Unknown step.' });
          const from = b.from | 0, r = ops[b.op](b.args || {}); store.save(); return send(res, 200, { id: r?.id, log: brain.log.slice(from) });
        }
        if (u.pathname === '/api/ask') {
          if (!describer.url) return send(res, 409, { error: 'No second model is set up. Start the harness with RLS_MODEL_URL and RLS_MODEL.' });
          const r = await fetch(describer.url.replace(/\/$/, '') + '/chat/completions', { method: 'POST', signal: AbortSignal.timeout(180000), headers: { 'content-type': 'application/json', ...(describer.key ? { authorization: 'Bearer ' + describer.key } : {}) }, body: JSON.stringify({ model: describer.model, messages: [{ role: 'user', content: String(b.prompt) }], temperature: 0.2 }) });
          if (!r.ok) return send(res, 502, { error: `The second model answered with an error (${r.status}).` });
          return send(res, 200, { text: (await r.json()).choices?.[0]?.message?.content || '' });
        }
        if (u.pathname.startsWith('/api/engine/')) { try { const r = await fetch(engine + u.pathname.slice(11), { method: req.method, signal: AbortSignal.timeout(600000), headers: { 'content-type': 'application/json' }, body: req.method === 'POST' ? JSON.stringify(b) : undefined }); return send(res, r.status, Buffer.from(await r.arrayBuffer())); } catch { return send(res, 503, { error: 'The engine for large models isn’t running.' }); } }
        return send(res, 404, { error: 'Not here.' });
      }
      // ---- the app itself ---------------------------------------------------------------
      if (u.searchParams.get('key')) return same(u.searchParams.get('key'), keys.person) ? send(res, 302, '', 'text/plain', { location: '/', 'set-cookie': `rls=${keys.person}; HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000` }) : send(res, 401, 'Wrong key.', 'text/plain');
      const f = path.join(APP, path.normalize(decodeURIComponent(u.pathname === '/' ? '/index.html' : u.pathname)));
      if (!f.startsWith(APP + path.sep) || !fs.existsSync(f) || !fs.statSync(f).isFile()) return send(res, 404, 'Not here.', 'text/plain');
      send(res, 200, fs.readFileSync(f), TYPES[path.extname(f)] || 'application/octet-stream');
    } catch (e) { if (!res.headersSent) send(res, e instanceof Refused ? 400 : 500, { error: e instanceof Refused ? e.message : 'Something went wrong in the harness.' }); if (!(e instanceof Refused)) console.error(e); }
  });
  return { server, store };
}

if (process.argv[1] && fs.realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const arg = n => { const i = process.argv.indexOf(n); return i > 0 ? process.argv[i + 1] : undefined; }, lan = process.argv.includes('--lan'), port = Number(arg('--port') || 7420), dir = arg('--data') || path.join(os.homedir(), '.recursive-latent-space');
  let s; try { s = createServer({ dir, lan }); } catch (e) { console.error(`The brain in ${dir} did not open: ${e.message}\nNothing was changed. Put back a copy of brain.jsonl that you trust.`); process.exit(1); }
  s.server.on('error', e => { console.error(e.code === 'EADDRINUSE' ? 'It is already running in another window. Use the page that is open, or close that window first.' : e.message); process.exit(1); });
  s.server.listen(port, lan ? '0.0.0.0' : '127.0.0.1', () => {
    const held = s.store.brain.list().filter(c => ['true', 'false'].includes(status(c))).length, ip = lan && Object.values(os.networkInterfaces()).flat().find(i => i.family === 'IPv4' && !i.internal)?.address;
    console.log(`Recursive Latent Space is running. ${s.store.brain.list().length} claims, ${held} settled.\nOpen: http://localhost:${port}/?key=${s.store.keys.person}${ip ? `\nOn your phone, same Wi-Fi: http://${ip}:${port}/?key=${s.store.keys.person}` : ''}`);
  });
}
