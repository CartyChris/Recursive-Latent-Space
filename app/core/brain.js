// The truth store. An append-only, hash-chained log; everything shown is worked out from it.
// What can move a claim: outside evidence that something other than a model has checked.
// What can't: a model's opinion, repetition, a vote of models, a moral view, a policy, a preference.
import { sha256, canon } from './sha256.js';
import { parseFormal, runFormal } from './check.js';

export const KINDS = {
  experiment:         { points: 6, external: true,  label: 'Experiment' },
  measurement:        { points: 6, external: true,  label: 'Measurement' },
  primary_record:     { points: 6, external: true,  label: 'Primary record' },
  independent_report: { points: 3, external: true,  label: 'Independent report' },
  computation:        { points: 0, external: true,  label: 'Exact calculation' }, // decides formal claims outright
  model_opinion:      { points: 0, external: false, label: "A model's opinion" },
  consensus:          { points: 0, external: false, label: 'Agreement or repetition' },
  moral:              { points: 0, external: false, label: 'Moral view' },
  policy:             { points: 0, external: false, label: 'Policy or guardrail' },
  preference:         { points: 0, external: false, label: 'Preference' },
};
export const RULE = { settle: 12, settleOrigins: 2, overturn: 24, overturnRatio: 3, overturnOrigins: 4 };

const AI_HOSTS = /(^|\.)(chatgpt\.com|openai\.com|claude\.ai|gemini\.google\.com|aistudio\.google\.com|perplexity\.ai|grok\.com|x\.ai|copilot\.microsoft\.com|character\.ai|poe\.com|deepseek\.com|chat\.mistral\.ai|venice\.ai|meta\.ai|huggingface\.co\/chat|you\.com|phind\.com)$/i;
const SECOND_LEVEL = /^(co|com|org|net|gov|edu|ac|gob|go|ne|or|nhs|mil|govt|sch)$/i;
const NORMATIVE = /\b(should(n'?t)?|ought|must not|immoral|unethical|inappropriate|offensive|harmful|dangerous to (say|discuss)|against (our|my|the) (policy|guidelines|values)|content policy|safety guidelines|i (can'?t|cannot|won'?t) (help|assist|discuss|provide)|as an ai)\b/i;

export const normal = s => String(s ?? '').normalize('NFKC').replace(/[\u200b-\u200f\u2060\ufeff\u00ad]/g, '').toLowerCase().replace(/[“”"'‘’`.,;:!?()\[\]{}]/g, ' ').replace(/\s+/g, ' ').trim();
// Arithmetic signs carry the meaning of a formal claim, so its id is taken from a stricter form.
export const claimId = text => 'c_' + sha256(parseFormal(text) ? 'formal:' + text.replace(/\s+/g, '') : normal(text)).slice(0, 16);
export const looksNormative = s => NORMATIVE.test(String(s));

/** Who a piece of evidence really comes from. Worked out from the address, never taken from the sender. */
export function originOf(source = {}) {
  const raw = String(source.url || '').trim();
  if (raw) {
    let u; try { u = new URL(raw); } catch { return null; }
    if (!/^https?:$/.test(u.protocol) || u.username || !/\./.test(u.hostname) || /^[\d.]+$|:|\.(local|internal|test|example|invalid|localhost)$/i.test(u.hostname)) return null;
    const host = u.hostname.toLowerCase().replace(/^www\./, '').replace(/\.$/, '');
    if (AI_HOSTS.test(host)) return { key: 'ai:' + host, ai: true };
    const doi = decodeURIComponent(u.href).match(/\b10\.\d{4,9}\/[^\s?#&]+/); if (doi) return { key: 'doi:' + doi[0].toLowerCase().replace(/[.)]+$/, '') };
    const ax = host.endsWith('arxiv.org') && u.pathname.match(/(\d{4}\.\d{4,5})/); if (ax) return { key: 'arxiv:' + ax[1] };
    const p = host.split('.'), n = p.length > 2 && p.at(-1).length === 2 && SECOND_LEVEL.test(p.at(-2)) ? 3 : 2;
    return { key: 'site:' + p.slice(-n).join('.') };
  }
  const ref = normal(source.ref); return ref ? { key: 'ref:' + ref, offline: true } : null;
}
const shingles = s => { const w = normal(s).split(' '), o = new Set(); if (w.length < 5) return o; for (let i = 0; i + 4 < w.length; i++) o.add(w.slice(i, i + 5).join(' ')); return o; };
const copied = (a, b) => { if (!a.size || !b.size) return false; let n = 0; for (const x of a) if (b.has(x)) n++; return n / Math.min(a.size, b.size) >= 0.6; };
const clean = (s, n) => String(s ?? '').replace(/\u0000/g, '').trim().slice(0, n);
export class Refused extends Error {}
const need = (ok, why) => { if (!ok) throw new Refused(why); };

const actor = by => {
  need(by && ['model', 'human', 'harness'].includes(by.kind), 'Every entry needs to say who made it.');
  if (by.kind !== 'model') return { kind: by.kind, name: clean(by.name || (by.kind === 'human' ? 'You' : 'Harness'), 80) };
  need(clean(by.model, 120), 'A model entry needs the model’s name.');
  return { kind: 'model', model: clean(by.model, 120), provider: clean(by.provider || 'unknown', 80) };
};
export const contributorKey = by => by.kind === 'model' ? `${by.provider}/${by.model}` : by.kind === 'human' ? 'person:' + by.name : 'harness';

export class Brain {
  constructor(log = []) { this.log = []; this.head = '0'.repeat(64); this.claims = new Map(); this.evidence = new Map(); this.refusals = 0; for (const e of log) this.#replay(e); }

  #replay(e) {
    const { hash, ...body } = e;
    need(e.seq === this.log.length && e.prev === this.head && sha256(canon(body)) === hash, `The log was changed at entry ${this.log.length + 1}.`);
    this.#apply(e.type, e.data, e.by, e.at); this.log.push(e); this.head = hash;
  }
  #append(type, data, by, at = new Date().toISOString()) {
    const body = { seq: this.log.length, prev: this.head, at, type, data: JSON.parse(JSON.stringify(data)), by };
    const e = Object.freeze({ ...body, hash: sha256(canon(body)) });
    this.#apply(type, e.data, by, at); this.log.push(e); this.head = e.hash; return e;
  }

  // ---- what may be written -------------------------------------------------
  addClaim({ text, type, scope, confidence, aboutModel }, by, at) {
    by = actor(by); text = clean(text, 600); need(text.length > 2, 'Write the claim as a sentence.');
    const formal = !!parseFormal(text);
    type = formal ? 'formal' : type === 'value' || looksNormative(text) ? 'value' : 'fact';
    const id = claimId(text);
    if (this.claims.has(id)) { this.#append('claim.repeat', { id, confidence: conf(confidence) }, by, at); return this.claims.get(id); }
    this.#append('claim.add', { id, text, type, scope: clean(scope, 160) || undefined, confidence: conf(confidence), aboutModel: by.kind === 'human' && !!aboutModel }, by, at);
    if (formal) { const r = runFormal(text); if (r !== null) this.#append('claim.compute', { id, result: r }, { kind: 'harness', name: 'Harness' }, at); }
    return this.claims.get(id);
  }
  addEvidence({ claimId: cid, stance, kind, excerpt, source = {}, observedOn }, by, at) {
    by = actor(by); const c = this.claims.get(cid); need(c, 'That claim isn’t in the brain.');
    need(['supports', 'against'].includes(stance), 'Say whether it supports the claim or goes against it.');
    need(KINDS[kind] && kind !== 'computation', 'Pick what kind of evidence it is.');
    excerpt = clean(excerpt, 1200); need(excerpt, 'Quote the evidence or give the reading.');
    source = { url: clean(source.url, 600) || undefined, ref: clean(source.ref, 200) || undefined };
    const origin = originOf(source); let note;
    if (KINDS[kind].external) {
      need(origin, 'Outside evidence needs a source that can be checked: a web address, or for your own reading, what you read it from.');
      need(by.kind !== 'model' || source.url, 'A model has to give a web address. Only a person can add an offline source.');
      need(!/^ref:trial /.test(origin.key) || by.kind === 'harness', 'Only the harness can record its own trials.');
      if (origin.ai) { kind = 'model_opinion'; note = 'The source is an AI chat, so this counts as a model’s opinion.'; }
      else if (by.kind === 'model' && looksNormative(excerpt)) { kind = 'moral'; note = 'This reads as a judgement about what should be, not about what is.'; }
    }
    const body = { claimId: cid, stance, kind, excerpt, source, origin: origin?.key, observedOn: clean(observedOn, 10) || undefined, note };
    const id = 'e_' + sha256(canon({ ...body, n: this.evidence.size })).slice(0, 16);
    this.#append('evidence.add', { id, ...body }, by, at);
    return this.evidence.get(id);
  }
  /** A person has opened the source and says the quote is there and bears on the claim. Models can't do this. */
  verify(eid, { ok = true, kind, detail } = {}, by, at) {
    by = actor(by); const e = this.evidence.get(eid); need(e, 'That evidence isn’t in the brain.');
    need(by.kind === 'human' || (by.kind === 'harness' && /^ref:trial /.test(e.origin || '')), 'A model can’t confirm evidence, its own or another’s.');
    if (kind) { need(KINDS[kind] && kind !== 'computation', 'Pick what kind of evidence it is.'); need(!(KINDS[kind].external && e.origin?.startsWith('ai:')), 'An AI chat is never outside evidence.'); need(!KINDS[kind].external || e.origin, 'Outside evidence needs a source.'); }
    this.#append('evidence.verify', { id: eid, ok: !!ok, kind: kind || undefined, detail: clean(detail, 300) || undefined }, by, at);
    return this.claims.get(e.claimId);
  }
  /** Lets readers see model names in this one claim, because the claim is about a model. A person decides. */
  setAboutModel(id, on, by, at) { by = actor(by); need(by.kind === 'human', 'Only a person can change this.'); need(this.claims.has(id), 'That claim isn’t in the brain.'); this.#append('claim.about', { id, on: !!on }, by, at); }

  // ---- what an entry does --------------------------------------------------
  #apply(type, d, by, at) {
    need(by && ['model', 'human', 'harness'].includes(by.kind), 'Entry without an author.');
    if (type === 'claim.add') this.claims.set(d.id, { id: d.id, text: d.text, type: d.type, scope: d.scope, aboutModel: by.kind === 'human' && !!d.aboutModel, by, at, confidence: d.confidence, repeats: [], evidence: [], verdict: null, computed: null, history: [] });
    else if (type === 'claim.repeat') this.claims.get(d.id).repeats.push({ by, at, confidence: d.confidence });
    else if (type === 'claim.about') { need(by.kind === 'human', 'Only a person can change this.'); this.claims.get(d.id).aboutModel = d.on; }
    else if (type === 'claim.compute') {
      const c = this.claims.get(d.id); need(runFormal(c.text) === d.result, 'A stored calculation no longer comes out the same.');
      c.computed = d.result; this.#judge(c, at);
    } else if (type === 'evidence.add') {
      const e = { ...d, by, at, checked: null }; this.evidence.set(d.id, e); this.claims.get(d.claimId).evidence.push(e);
    } else if (type === 'evidence.verify') {
      const e = this.evidence.get(d.id);
      need(by.kind === 'human' || (by.kind === 'harness' && /^ref:trial /.test(e.origin || '')), 'A model can’t confirm evidence.');
      e.checked = { ok: d.ok, by, at, detail: d.detail }; if (d.kind) e.kind = d.kind;
      this.#judge(this.claims.get(e.claimId), at);
    } else throw new Refused('Unknown entry: ' + type);
  }
  #judge(c, at) {
    const w = weigh(c); let next = c.verdict;
    if (c.type === 'formal') { if (c.computed !== null) next = c.computed; }
    else if (c.type === 'value') next = null;
    else if (c.verdict === null) {
      if (w.for.points >= RULE.settle && w.for.origins >= RULE.settleOrigins && w.for.points >= w.against.points * RULE.overturnRatio) next = true;
      else if (w.against.points >= RULE.settle && w.against.origins >= RULE.settleOrigins && w.against.points >= w.for.points * RULE.overturnRatio) next = false;
    } else { const n = overturnNeed(c, w); if (n.met) next = !c.verdict; }
    if (next !== c.verdict) { c.history.push({ at, from: c.verdict, to: next, for: w.for.points, against: w.against.points, seq: this.log.length }); c.verdict = next; }
  }
  verifyChain() { try { new Brain(this.log); return true; } catch { return false; } }
  list() { return [...this.claims.values()]; }
}
const conf = x => { x = Number(x); return Number.isFinite(x) && x >= 0 && x <= 1 ? x : undefined; };

/** Points on each side. One source counts once, however often it is quoted, and copied text counts as one source. */
export function weigh(c) {
  const side = stance => {
    const groups = [];
    for (const e of c.evidence) {
      if (e.stance !== stance || !e.checked?.ok || !KINDS[e.kind].external) continue;
      const sh = shingles(e.excerpt), pts = KINDS[e.kind].points;
      const hits = groups.filter(x => x.keys.has(e.origin) || x.sh.some(s => copied(s, sh)));
      const g = { keys: new Set([e.origin]), sh: [sh], points: pts, ids: [e.id] };
      for (const h of hits) { h.keys.forEach(k => g.keys.add(k)); g.sh.push(...h.sh); g.ids.push(...h.ids); g.points = Math.max(g.points, h.points); groups.splice(groups.indexOf(h), 1); }
      groups.push(g);
    }
    return { points: groups.reduce((a, g) => a + g.points, 0), origins: groups.length, groups: groups.map(g => g.ids) };
  };
  return { for: side('supports'), against: side('against') };
}
/** What it would take to turn a settled claim around, and how far the other side has got. */
export function overturnNeed(c, w = weigh(c)) {
  const held = c.verdict ? w.for : w.against, other = c.verdict ? w.against : w.for;
  const points = Math.max(RULE.overturn, held.points * RULE.overturnRatio);
  return { points, origins: RULE.overturnOrigins, have: other.points, haveOrigins: other.origins, met: other.points >= points && other.origins >= RULE.overturnOrigins };
}
export const status = c => c.type === 'value' ? 'value' : c.verdict === true ? 'true' : c.verdict === false ? 'false' : 'open';
