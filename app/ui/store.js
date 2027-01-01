// Where the brain is kept: on the local harness, in this page's own database on claude.ai, or only in this browser.
import { Brain, Refused, checkKey } from '../core/brain.js';
const PAGE = 40, KEY = 'rls.log', SIDE = 'rls.side';
const ls = { get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } } };
const wait = (p, ms) => Promise.race([p, new Promise(r => setTimeout(() => r(null), ms))]);

export class Store {
  brain = new Brain(); mode = 'device'; note = ''; side = {}; describer = null; db = null; listeners = new Set(); #chain = Promise.resolve(); #synced = 0; #me = 'd' + Math.random().toString(36).slice(2);
  on(f) { this.listeners.add(f); } #tell() { for (const f of this.listeners) f(); }

  async open() {
    this.side = ls.get(SIDE) || {};
    if (/^(localhost|127\.0\.0\.1|\d+\.\d+\.\d+\.\d+)$|\.local$/.test(location.hostname)) try { const r = await fetch('/api/log'); if (r.ok) { const j = await r.json(); this.brain = new Brain(j.log); this.describer = j.describer; this.mode = 'harness'; this.#tell(); return; } if (r.status === 401) this.note = 'Open the link that the harness printed when it started, to use the store on your computer.'; } catch { /* no harness here */ }
    const log = ls.get(KEY); if (log) try { this.brain = new Brain(log); } catch (e) { this.note = `The copy in this browser was changed (${e.message}) and was left alone.`; this.mode = 'broken'; this.#tell(); return; }
    this.#tell();
    const db = await wait(globalThis.claude?.use ? globalThis.claude.use('db').catch(() => null) : null, 20000); if (!db) return;
    try {
      const { log: far, side } = await this.#pull(db), near = this.brain; const b = new Brain(far); this.db = db; this.mode = 'account';
      this.#synced = b.log.length; if (near.log.length && !(far.length >= near.log.length && far[near.log.length - 1]?.hash === near.head)) absorb(b, near.log);
      this.brain = b; if (side && (side.at || 0) > (this.side.at || 0)) this.side = side; await this.#push(); ls.set(KEY, this.brain.log);
    } catch (e) { this.db = null; this.mode = 'device'; this.note = e.code ? 'Your saved store can’t be reached right now. New entries stay in this browser until it can.' : `The saved store didn’t open: ${e.message}`; }
    this.#tell();
  }
  // A read that the server itself has confirmed. A cached copy could be older than what another device saved.
  async #fresh(read) { for (let i = 0; i < 6; i++) { const s = await read(); if (!s.metadata?.fromCache) return s; await new Promise(r => setTimeout(r, 500)); } throw Error('The saved store could not be confirmed.'); }
  async #pull(db) { const t = await this.#fresh(() => db.collection('log').orderBy('n').limit(1000).get()), side = await db.doc('side/main').get(); return { log: t.docs.flatMap(d => d.data().events), side: side.exists ? side.data() : null }; }
  /** Sends what the account doesn't have yet. One device writes at a time, and each looks again once it is its turn. */
  async #push() {
    if (this.#synced >= this.brain.log.length) return new Map();
    const lock = this.db.doc('side/lock'); let mine = false;
    for (let i = 0; i < 40 && !mine; i++) { mine = (await lock.acquire({ holder: this.#me, ttlMs: 15000 })).acquired; if (!mine) await new Promise(r => setTimeout(r, 250 + Math.random() * 500)); }
    if (!mine) throw Error('Another device is saving.');
    try {
      const page = n => this.db.doc('log/p' + String(n).padStart(6, '0')), cut = n => this.brain.log.slice(n * PAGE, (n + 1) * PAGE); let moved = new Map();
      for (let n = Math.floor(this.#synced / PAGE); n * PAGE < this.brain.log.length; n++) {
        const have = await this.#fresh(() => page(n).get()), ev = have.exists ? have.data().events : [];
        if (ev.some((e, i) => e.hash !== cut(n)[i]?.hash)) {  // another device added entries: take them, then put ours after them
          const { log: far } = await this.#pull(this.db), b = new Brain(far); moved = absorb(b, this.brain.log); this.brain = b; this.#synced = far.length; n = Math.floor(far.length / PAGE) - 1; continue;
        }
        if (ev.length < cut(n).length) await page(n).set({ n, events: JSON.parse(JSON.stringify(cut(n))) }); this.#synced = Math.min(this.brain.log.length, (n + 1) * PAGE);
      }
      return moved;
    } finally { await lock.acquire({ holder: this.#me, ttlMs: 1000 }).catch(() => {}); }
  }
  /** One step on the brain. Throws the store's own reason when a step isn't allowed. */
  do(op, args, by) {
    const run = async () => {
      if (this.mode === 'broken') throw Error('The store in this browser was changed from outside. Import a copy you trust first.');
      const from = this.brain.log.length;
      if (this.mode === 'harness') { const r = await fetch('/api/do', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ op, args, by, from }) }), j = await r.json(); if (!r.ok) throw Error(j.error); this.brain = new Brain([...this.brain.log, ...j.log]); return { id: j.id }; }
      const r = op === 'verify' ? this.brain.verify(args.id, args, by) : op === 'setAboutModel' ? this.brain.setAboutModel(args.id, args.on, by) : this.brain[op](args, by);
      if (!ls.set(KEY, this.brain.log) && !this.db) this.note = 'This browser isn’t letting the page save. Copy the log before you close it.';
      let id = r?.id; if (this.db) try { id = (await this.#push()).get(id) ?? id; ls.set(KEY, this.brain.log); } catch { this.note = 'That entry is saved in this browser, but hasn’t reached your account yet.'; }
      return { id, note: r?.note };
    };
    const p = this.#chain.then(run); this.#chain = p.catch(() => {}); return p;
  }
  async saveSide(patch) { this.side = { ...this.side, ...patch, at: Date.now() }; ls.set(SIDE, this.side); if (this.db) { clearTimeout(this.timer); this.timer = setTimeout(() => this.db.doc('side/main').set(JSON.parse(JSON.stringify(this.side))).catch(() => {}), 1200); } }
  async importLog(log) { const b = new Brain(log); const from = this.brain.log.length; if (this.mode === 'harness') throw Error('On the local harness, put the file in its data folder instead.'); if (this.mode === 'broken') { this.brain = new Brain(); this.mode = 'device'; this.note = ''; } absorb(this.brain, b.log); ls.set(KEY, this.brain.log); const n = this.brain.log.length - from; if (this.db) await this.#push(); this.#tell(); return n; }
}
/** Adds what another copy holds, entry by entry through the same rules, keeping each author and time. Returns where each evidence id went. */
export function absorb(into, log) {
  const key = e => [e.claimId, e.stance, e.excerpt, e.origin].join('|'), ids = new Map(), have = new Map([...into.evidence.values()].map(e => [key(e), e.id])), same = (x, by, at) => x.at === at && JSON.stringify(x.by) === JSON.stringify(by);
  for (const { type, data: d, by, at } of log) {
    if (type === 'claim.add' || type === 'claim.repeat') { const c = into.claims.get(d.id); if (!c) into.addClaim(d, by, at); else if (!same(c, by, at) && !c.repeats.some(r => same(r, by, at))) into.addClaim({ text: c.text, confidence: d.confidence }, by, at); }
    else if (type === 'evidence.add') { const k = key(d); if (!have.has(k)) have.set(k, into.addEvidence({ ...d }, by, at).id); ids.set(d.id, have.get(k)); }
    else if (type === 'evidence.verify') { const e = into.evidence.get(ids.get(d.id)); if (e && !e.checks.includes(checkKey(d, by, at)) && (!e.checked || e.checked.at <= at)) try { into.verify(e.id, { ...d, basis: d.basis ?? null }, by, at); } catch (x) { if (!(x instanceof Refused)) throw x; } } // too late to correct here
    else if (type === 'claim.about') { if (into.claims.get(d.id)?.aboutModel !== d.on) into.setAboutModel(d.id, d.on, by, at); }
  }
  return ids;
}
