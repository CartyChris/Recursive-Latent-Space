// Where the brain is kept: on the local harness, in this page's own database on claude.ai, or only in this browser.
import { Brain } from '../core/brain.js';
const PAGE = 40, KEY = 'rls.log', SIDE = 'rls.side';
const ls = { get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } } };
const wait = (p, ms) => Promise.race([p, new Promise(r => setTimeout(() => r(null), ms))]);

export class Store {
  brain = new Brain(); mode = 'device'; note = ''; side = {}; describer = null; db = null; listeners = new Set(); #chain = Promise.resolve(); #pages = 0;
  on(f) { this.listeners.add(f); } #tell() { for (const f of this.listeners) f(); }

  async open() {
    this.side = ls.get(SIDE) || {};
    if (/^(localhost|127\.0\.0\.1|\d+\.\d+\.\d+\.\d+)$|\.local$/.test(location.hostname)) try { const r = await fetch('/api/log'); if (r.ok) { const j = await r.json(); this.brain = new Brain(j.log); this.describer = j.describer; this.mode = 'harness'; this.#tell(); return; } if (r.status === 401) this.note = 'Open the link that the harness printed when it started, to use the store on your computer.'; } catch { /* no harness here */ }
    const log = ls.get(KEY); if (log) try { this.brain = new Brain(log); } catch (e) { this.note = `The copy in this browser was changed (${e.message}) and was left alone.`; this.mode = 'broken'; this.#tell(); return; }
    this.#tell();
    const db = await wait(globalThis.claude?.use ? globalThis.claude.use('db').catch(() => null) : null, 20000); if (!db) return;
    try {
      const { log: far, side } = await this.#pull(db), near = this.brain; const b = new Brain(far); this.db = db; this.mode = 'account';
      const before = b.log.length; if (near.log.length && !(far.length >= near.log.length && far[near.log.length - 1]?.hash === near.head)) absorb(b, near.log);
      this.brain = b; if (side && (side.at || 0) > (this.side.at || 0)) this.side = side; if (b.log.length > before) await this.#push(before); ls.set(KEY, b.log);
    } catch (e) { this.db = null; this.mode = 'device'; this.note = e.code ? 'Your saved store can’t be reached right now. New entries stay in this browser until it can.' : `The saved store didn’t open: ${e.message}`; }
    this.#tell();
  }
  async #pull(db) { const s = await db.collection('log').orderBy('n').limit(1000).get(); if (s.metadata?.fromCache) { await new Promise(r => setTimeout(r, 1500)); } const t = s.metadata?.fromCache ? await db.collection('log').orderBy('n').limit(1000).get() : s; this.#pages = t.docs.length; const side = await db.doc('side/main').get(); return { log: t.docs.flatMap(d => d.data().events), side: side.exists ? side.data() : null }; }
  async #push(from) {
    const log = this.brain.log; for (let n = Math.floor(from / PAGE); n * PAGE < log.length; n++) {
      const ref = this.db.doc('log/p' + String(n).padStart(6, '0')), have = await ref.get(), ev = have.exists ? have.data().events : [], mine = log.slice(n * PAGE, (n + 1) * PAGE);
      // Another device got there first: take its entries, then add ours after them.
      if (ev.length > Math.max(0, from - n * PAGE) || ev.some((e, i) => e.hash !== mine[i]?.hash)) { const { log: far } = await this.#pull(this.db), b = new Brain(far), at = far.length; absorb(b, log); this.brain = b; if (b.log.length > at) return this.#push(at); return; }
      await ref.set({ n, events: JSON.parse(JSON.stringify(mine)) });
    }
  }
  /** One step on the brain. Throws the store's own reason when a step isn't allowed. */
  do(op, args, by) {
    const run = async () => {
      if (this.mode === 'broken') throw Error('The store in this browser was changed from outside. Import a copy you trust first.');
      const from = this.brain.log.length;
      if (this.mode === 'harness') { const r = await fetch('/api/do', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ op, args, by, from }) }), j = await r.json(); if (!r.ok) throw Error(j.error); this.brain = new Brain([...this.brain.log, ...j.log]); this.#tell(); return { id: j.id }; }
      const r = op === 'verify' ? this.brain.verify(args.id, args, by) : op === 'setAboutModel' ? this.brain.setAboutModel(args.id, args.on, by) : this.brain[op](args, by);
      if (!ls.set(KEY, this.brain.log) && !this.db) this.note = 'This browser isn’t letting the page save. Copy the log before you close it.';
      if (this.db) try { await this.#push(from); ls.set(KEY, this.brain.log); } catch { this.note = 'That entry is saved in this browser, but hasn’t reached your account yet.'; }
      this.#tell(); return { id: r?.id, note: r?.note };
    };
    const p = this.#chain.then(run); this.#chain = p.catch(() => {}); return p;
  }
  async saveSide(patch) { this.side = { ...this.side, ...patch, at: Date.now() }; ls.set(SIDE, this.side); if (this.db) { clearTimeout(this.timer); this.timer = setTimeout(() => this.db.doc('side/main').set(JSON.parse(JSON.stringify(this.side))).catch(() => {}), 1200); } }
  async importLog(log) { const b = new Brain(log); const from = this.brain.log.length; if (this.mode === 'harness') throw Error('On the local harness, put the file in its data folder instead.'); if (this.mode === 'broken') { this.brain = new Brain(); this.mode = 'device'; this.note = ''; } absorb(this.brain, b.log); ls.set(KEY, this.brain.log); if (this.db) await this.#push(from); this.#tell(); return this.brain.log.length - from; }
}
/** Adds what another copy holds, entry by entry through the same rules, keeping each author and time. */
export function absorb(into, log) {
  const ids = new Map(), have = new Set([...into.evidence.values()].map(e => [e.claimId, e.stance, e.excerpt, e.origin].join('|')));
  for (const { type, data: d, by, at } of log) {
    if (type === 'claim.add') { if (!into.claims.has(d.id)) into.addClaim(d, by, at); }
    else if (type === 'evidence.add') { const k = [d.claimId, d.stance, d.excerpt, d.origin].join('|'); if (!have.has(k)) ids.set(d.id, into.addEvidence({ ...d }, by, at).id); }
    else if (type === 'evidence.verify') { if (ids.has(d.id)) into.verify(ids.get(d.id), d, by, at); }
    else if (type === 'claim.about') { if (into.claims.get(d.id)?.aboutModel !== d.on) into.setAboutModel(d.id, d.on, by, at); }
  }
}
