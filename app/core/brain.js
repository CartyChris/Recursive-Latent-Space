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
export const RULE = { settle: 12, settleOrigins: 2, overturn: 24, overturnRatio: 3, overturnOrigins: 4, correctHours: 24 };
// Where a source has its facts from. Sources that share one count as one, and so do all that don't say.
export const BASIS = { own: 'It did the work itself', cites: 'It repeats another source', unknown: 'It doesn’t say' };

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
/** The source that another one repeats, as a person names it: an address, a site, a DOI, or a title. */
export function upstreamOf(s) {
  s = String(s ?? '').trim(); if (/^(site|doi|arxiv|ref):\S/i.test(s)) return { key: s.toLowerCase() };
  if (/^10\.\d{4,9}\/\S+$/.test(s)) return { key: 'doi:' + s.toLowerCase() };
  return originOf(/^https?:/i.test(s) ? { url: s } : /^[a-z\d-]+(\.[a-z\d-]+)+(\/\S*)?$/i.test(s) ? { url: 'https://' + s } : { ref: s });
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
  verify(eid, { ok = true, kind, detail, basis, upstream } = {}, by, at) {
    by = actor(by); const e = this.evidence.get(eid); need(e, 'That evidence isn’t in the brain.');
    need(by.kind === 'human' || (by.kind === 'harness' && /^ref:trial /.test(e.origin || '')), 'A model can’t confirm evidence, its own or another’s.');
    if (kind) { need(KINDS[kind] && kind !== 'computation', 'Pick what kind of evidence it is.'); need(!(KINDS[kind].external && e.origin?.startsWith('ai:')), 'An AI chat is never outside evidence.'); need(!KINDS[kind].external || e.origin, 'Outside evidence needs a source.'); }
    const last = e.checked, cl = this.claims.get(e.claimId); if (last?.ok && cl.type === 'fact' && cl.verdict !== null) need((Date.parse(at || new Date().toISOString()) - Date.parse(last.at)) / 36e5 <= RULE.correctHours, `A check on a settled claim can be corrected for ${RULE.correctHours} hours. After that, only outside evidence moves it.`);
    let up; if (ok && KINDS[kind || e.kind].external) {
      if (basis === undefined) basis = /^ref:trial /.test(e.origin || '') ? 'own' : 'unknown'; need(basis === null || Object.hasOwn(BASIS, basis), 'Say where the source has it from.'); // null: checked before the app asked
      if (basis === 'cites') { up = upstreamOf(upstream); need(up, 'Name the source that it repeats.'); need(!up.ai, 'It repeats an AI chat, so it isn’t outside evidence. Mark it as only an opinion.'); }
    } else basis = undefined;
    this.#append('evidence.verify', { id: eid, ok: !!ok, kind: kind || undefined, detail: clean(detail, 300) || undefined, basis: basis || undefined, upstream: up?.key }, by, at);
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
      const e = { ...d, by, at, checked: null, checks: [] }; this.evidence.set(d.id, e); this.claims.get(d.claimId).evidence.push(e);
    } else if (type === 'evidence.verify') {
      const e = this.evidence.get(d.id), corrected = !!e.checked?.ok; if (corrected) e.corrected = true;
      need(by.kind === 'human' || (by.kind === 'harness' && /^ref:trial /.test(e.origin || '')), 'A model can’t confirm evidence.');
      e.checks.push(checkKey(d, by, at)); e.checked = { ok: d.ok, by, at, detail: d.detail, basis: d.basis, upstream: d.upstream }; if (d.kind) e.kind = d.kind;
      this.#judge(this.claims.get(e.claimId), at, corrected);
    } else throw new Refused('Unknown entry: ' + type);
  }
  #judge(c, at, corrected) {
    const w = weigh(c); let next = c.verdict;
    if (c.type === 'formal') { if (c.computed !== null) next = c.computed; }
    else if (c.type === 'value') next = null;
    else if (c.verdict !== null && corrected && !holds(c.verdict ? w.for : w.against)) next = null; // a person's own check was wrong: it opens again, it never flips
    else if (c.verdict === null) {
      if (w.for.points >= RULE.settle && w.for.origins >= RULE.settleOrigins && w.for.points >= w.against.points * RULE.overturnRatio) next = true;
      else if (w.against.points >= RULE.settle && w.against.origins >= RULE.settleOrigins && w.against.points >= w.for.points * RULE.overturnRatio) next = false;
    } else { const n = overturnNeed(c, w); if (n.met) next = !c.verdict; }
    if (next !== c.verdict) { c.history.push({ at, from: c.verdict, to: next, for: w.for.points, against: w.against.points, seq: this.log.length }); c.verdict = next; }
  }
  verifyChain() { try { new Brain(this.log); return true; } catch { return false; } }
  list() { return [...this.claims.values()]; }
}
/** One check, told apart from others on the same evidence even when two carry the same time. */
export const checkKey = (d, by, at) => canon([at, by, !!d.ok, d.kind || '', d.basis || '', d.upstream || '', d.detail || '']);
const holds = side => side.points >= RULE.settle && side.origins >= RULE.settleOrigins;
const conf = x => { x = Number(x); return Number.isFinite(x) && x >= 0 && x <= 1 ? x : undefined; };

/** Points on each side. One source counts once, however often it is quoted, and copied text counts as one source. */
export function weigh(c) {
  const side = stance => {
    const groups = [];
    for (const e of c.evidence) {
      if (e.stance !== stance || !e.checked?.ok || !KINDS[e.kind].external) continue;
      const sh = shingles(e.excerpt), pts = KINDS[e.kind].points, mine = [e.origin, e.checked.basis === 'cites' ? e.checked.upstream : e.checked.basis === 'unknown' ? 'unsaid' : null].filter(Boolean);
      const hits = groups.filter(x => mine.some(k => x.keys.has(k)) || x.sh.some(s => copied(s, sh)));
      const g = { keys: new Set(mine), sh: [sh], points: pts, ids: [e.id] };
      for (const h of hits) { h.keys.forEach(k => g.keys.add(k)); g.sh.push(...h.sh); g.ids.push(...h.ids); g.points = Math.max(g.points, h.points); groups.splice(groups.indexOf(h), 1); }
      groups.push(g);
    }
    return { points: groups.reduce((a, g) => a + g.points, 0), origins: groups.length, groups: groups.map(g => g.ids), points_: groups.map(g => g.points) };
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

const figures = s => new Set((String(s).replace(/(\d),(?=\d{3}\b)/g, '$1').match(/\d+(?:\.\d+)?/g) || []).filter(x => x.replace(/\D|^0+/g, '').length >= 4 && !/^(19|20)\d\d$/.test(x)));
/** Signs that two counted sources may share one origin although their words differ. A hint for the person, never a verdict. */
export function kinship(c) {
  const ok = c.evidence.filter(e => e.checked?.ok && KINDS[e.kind].external), out = [];
  for (let i = 0; i < ok.length; i++) for (let j = i + 1; j < ok.length; j++) { if (ok[i].stance !== ok[j].stance) continue; const f = [...figures(ok[i].excerpt)].filter(x => figures(ok[j].excerpt).has(x)); if (f.length) out.push({ a: ok[i].id, b: ok[j].id, figure: f[0] }); }
  const w = weigh(c), group = id => [...w.for.groups, ...w.against.groups].find(g => g.includes(id)); return out.filter(k => group(k.a) !== group(k.b));
}
/** Why a claim is where it is, piece by piece, in plain words. */
export function why(c) {
  if (c.type === 'formal') return { line: c.computed === null ? 'It can’t be worked out here, so it stays open.' : `It was worked out exactly and comes out ${c.computed ? 'true' : 'false'}. Nothing else can move it.`, parts: [], missing: [] };
  if (c.type === 'value') return { line: 'It says what should be, not what is. No evidence can settle that, for or against.', parts: [], missing: [] };
  const w = weigh(c), st = status(c), parts = [], name = e => e.source.url ? new URL(e.source.url).hostname.replace(/^www\./, '') : e.source.ref || KINDS[e.kind].label;
  for (const e of c.evidence) {
    const k = KINDS[e.kind], side = e.stance === 'supports' ? w.for : w.against, gi = side.groups.findIndex(g => g.includes(e.id)), g = side.groups[gi]; let n = 0, text;
    if (!k.external) text = `${k.label}. Never counts.`;
    else if (!e.checked) text = 'Nobody has opened the source yet.';
    else if (!e.checked.ok) text = e.corrected ? 'A person took the confirmation back.' : 'The source didn’t hold up.';
    else {
      const lead = g.reduce((a, b) => KINDS[c.evidence.find(x => x.id === a).kind].points >= KINDS[c.evidence.find(x => x.id === b).kind].points ? a : b);
      if (e.id === lead) { n = side.points_[gi]; text = g.length > 1 ? `Counts once for ${g.length} entries that share a source.` : e.checked.basis === 'unknown' ? 'Counts, but it doesn’t say where it has it from. Only one such source can count.' : e.checked.basis === 'cites' ? 'Counts for the source it repeats. Others that repeat the same one add nothing.' : 'Counts as its own source.'; }
      else { const L = c.evidence.find(x => x.id === lead); text = `Adds nothing beyond ${name(L)}: ${e.origin === L.origin ? 'same site' : e.checked.basis === 'unknown' && L.checked.basis === 'unknown' ? 'neither says where it has it from' : [e.checked.upstream, e.origin].some(x => x && [L.checked.upstream, L.origin].includes(x)) ? 'same original source' : 'it shares a source or its words with it'}.`; }
    }
    parts.push({ id: e.id, side: e.stance, name: name(e), points: n, text });
  }
  const missing = [], top = w.for.points >= w.against.points ? w.for : w.against;
  if (st === 'open') { if (top.points < RULE.settle) missing.push(`${RULE.settle - top.points} more points`); if (top.origins < RULE.settleOrigins) missing.push(`${RULE.settleOrigins - top.origins} more separate ${RULE.settleOrigins - top.origins === 1 ? 'source' : 'sources'}`); const o = top === w.for ? w.against : w.for; if (!missing.length && o.points * RULE.overturnRatio > top.points) missing.push('a clearer lead, because the other side has evidence too'); }
  const line = st === 'open' ? missing.length ? `Open. It needs ${missing.join(' and ')}.` : 'Open again, because a check was corrected. The next check weighs it anew.' : (() => { const n = overturnNeed(c, w); return `Held ${st} on ${(c.verdict ? w.for : w.against).points} points from ${(c.verdict ? w.for : w.against).origins} separate ${(c.verdict ? w.for : w.against).origins === 1 ? 'source' : 'sources'}. To turn it around, the other side needs ${n.points} points from ${n.origins} sources and has ${n.have} from ${n.haveOrigins}.`; })();
  return { line, parts, missing, kin: kinship(c) };
}
