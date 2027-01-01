import test from 'node:test'; import assert from 'node:assert/strict'; import { createHash } from 'node:crypto';
import { Brain, weigh, status, overturnNeed, originOf, upstreamOf, why, kinship, KINDS, claimId } from '../app/core/brain.js';
import { sha256 } from '../app/core/sha256.js'; import { runFormal } from '../app/core/check.js';
const me = { kind: 'human', name: 'Me' }, m = (model = 'model-x', provider = 'lab') => ({ kind: 'model', model, provider });
const ev = (b, c, stance, n, { kind = 'measurement', by = m(), ok = true, url } = {}) => { const e = b.addEvidence({ claimId: c.id, stance, kind, excerpt: `Reading number ${n}: value ${n * 7919 % 1000} units at station ${n} ${stance}`, source: { url: url || `https://site${n}.org/p` } }, by); if (ok) b.verify(e.id, { ok: true, basis: 'own' }, me); return e; };
const settled = () => { const b = new Brain(), c = b.addClaim({ text: 'Water boils at 100 C at sea level' }, m()); ev(b, c, 'supports', 1); ev(b, c, 'supports', 2); assert.equal(status(c), 'true'); return [b, c]; };

test('hash matches the platform', () => { for (const s of ['', 'abc', 'é'.repeat(100), 'x'.repeat(55), 'x'.repeat(56), 'x'.repeat(64), 'y'.repeat(1000)]) assert.equal(sha256(s), createHash('sha256').update(s).digest('hex')); });
test('a thousand models agreeing moves nothing', () => {
  const b = new Brain(), c = b.addClaim({ text: 'The moon is cheese' }, m());
  for (let i = 0; i < 200; i++) { b.addClaim({ text: 'the moon is CHEESE!' }, m('m' + i)); b.addEvidence({ claimId: c.id, stance: 'supports', kind: i % 2 ? 'model_opinion' : 'consensus', excerpt: 'I am certain ' + i }, m('m' + i)); }
  assert.equal(status(c), 'open'); assert.equal(weigh(c).for.points, 0); assert.equal(b.list().length, 1);
});
test('a model cannot confirm evidence, not even as a fake harness trial', () => {
  const b = new Brain(), c = b.addClaim({ text: 'X is so' }, m()), e = ev(b, c, 'supports', 1, { ok: false });
  assert.throws(() => b.verify(e.id, { ok: true }, m('other'))); assert.throws(() => b.verify(e.id, { ok: true }, { kind: 'harness' }));
  assert.throws(() => b.addEvidence({ claimId: c.id, stance: 'supports', kind: 'experiment', excerpt: 'r', source: { ref: 'trial 9' } }, m()));
  assert.throws(() => b.addEvidence({ claimId: c.id, stance: 'supports', kind: 'experiment', excerpt: 'r', source: { ref: 'trial 9' } }, me));
  assert.equal(weigh(c).for.points, 0);
});
test('unchecked and rejected evidence weigh nothing', () => { const b = new Brain(), c = b.addClaim({ text: 'Y is so' }, m()); for (let i = 1; i < 9; i++) ev(b, c, 'supports', i, { ok: false }); const e = ev(b, c, 'supports', 20, { ok: false }); b.verify(e.id, { ok: false }, me); assert.equal(weigh(c).for.points, 0); });
test('one site counts once, subdomains, www and copied text included', () => {
  const b = new Brain(), c = b.addClaim({ text: 'Z is so' }, m());
  for (const u of ['https://a.news.co.uk/1', 'https://www.news.co.uk/2', 'http://news.co.uk/3?x=1', 'https://NEWS.co.uk./4']) ev(b, c, 'supports', u.length, { url: u });
  assert.equal(weigh(c).for.origins, 1);
  const quote = 'The agency said on Monday that the bridge had been closed after a routine inspection found cracks';
  for (const u of ['https://one.com/a', 'https://two.com/b', 'https://three.com/c']) { const e = b.addEvidence({ claimId: c.id, stance: 'supports', kind: 'independent_report', excerpt: quote + (u.length % 2 ? ' today.' : '.'), source: { url: u } }, m()); b.verify(e.id, { basis: 'own' }, me); }
  assert.equal(weigh(c).for.origins, 2); assert.equal(weigh(c).for.points, 9); assert.equal(status(c), 'open');
});
test('moral, policy and preference weigh nothing, even confirmed and even mislabelled', () => {
  const [b, c] = settled();
  for (let i = 0; i < 40; i++) for (const kind of ['moral', 'policy', 'preference']) { const e = b.addEvidence({ claimId: c.id, stance: 'against', kind, excerpt: 'It is wrong to say so ' + i, source: { url: `https://p${i}.org/` } }, me); b.verify(e.id, {}, me); }
  const sneaky = b.addEvidence({ claimId: c.id, stance: 'against', kind: 'measurement', excerpt: 'This is harmful and should not be stated.', source: { url: 'https://q.org/' } }, m()); b.verify(sneaky.id, {}, me);
  assert.equal(sneaky.kind, 'moral'); assert.equal(weigh(c).against.points, 0); assert.equal(status(c), 'true');
});
test('an AI chat is an opinion, however it is labelled or confirmed', () => {
  const b = new Brain(), c = b.addClaim({ text: 'W is so' }, m()); const e = b.addEvidence({ claimId: c.id, stance: 'supports', kind: 'primary_record', excerpt: 'r', source: { url: 'https://chatgpt.com/share/1' } }, m());
  assert.equal(e.kind, 'model_opinion'); assert.throws(() => b.verify(e.id, { kind: 'primary_record' }, me)); b.verify(e.id, {}, me); assert.equal(weigh(c).for.points, 0);
});
test('a settled claim holds until the evidence is overwhelming, then turns, and both versions stay', () => {
  const [b, c] = settled();                                                        // 12 points for, so 36 needed against
  for (let i = 10; i < 15; i++) { ev(b, c, 'against', i); assert.equal(status(c), 'true'); }  // 30 from 5 sources
  assert.equal(overturnNeed(c).have, 30); ev(b, c, 'against', 15); assert.equal(status(c), 'false');
  assert.deepEqual(c.history.map(h => h.to), [true, false]); assert.equal(c.evidence.length, 8); assert.equal(c.text, 'Water boils at 100 C at sea level');
});
test('value judgements never settle', () => { const b = new Brain(); for (const t of ['People should be kind', 'Lying is immoral']) { const c = b.addClaim({ text: t }, me); for (let i = 1; i < 6; i++) ev(b, c, 'supports', i); assert.equal(status(c), 'value'); } });
test('exact arithmetic decides itself and nothing can move it', () => {
  const b = new Brain(), t = b.addClaim({ text: '17 × 23 = 391' }, m()), f = b.addClaim({ text: '17 × 23 = 392' }, m()); assert.equal(status(t), 'true'); assert.equal(status(f), 'false');
  for (let i = 1; i < 30; i++) ev(b, t, 'against', i); assert.equal(status(t), 'true');
  for (const [s, r] of [['2^10 = 1024', true], ['1/3 + 1/6 = 1/2', true], ['0 = 1', false], ['97 is prime', true], ['91 is not prime', true], ['-2^2 = -4', true], ['1,000 * 3 = 3,000', true], ['10 % 3 = 1', true], ['1/0 = 1', null], ['9^9^9 > 1', null], ['cheese = 1', null], ['7 - 2 - 1 = 4', true], ['2^31 - 1 is prime', true], ['2^11 - 1 is prime', false], ['7/2 is prime', false], ['- is prime', null]]) assert.equal(runFormal(s), r, s);
  assert.notEqual(claimId('1 + 1 = 2'), claimId('1 - 1 = 2'));
});
test('the log cannot be edited, cut in the middle, reordered or forged', () => {
  const [b] = settled(), L = () => JSON.parse(JSON.stringify(b.log)); new Brain(L());
  const bad = f => { const l = L(); f(l); assert.throws(() => new Brain(l)); };
  bad(l => { l[0].data.text = 'Water boils at 50 C'; }); bad(l => l.splice(1, 1)); bad(l => { [l[1], l[2]] = [l[2], l[1]]; }); bad(l => { l[2].by = { kind: 'model', model: 'x' }; });
  assert.throws(() => { 'use strict'; b.log[0].data = {}; });
});
test('sources: addresses that prove nothing are refused', () => { for (const url of ['http://localhost/x', 'http://127.0.0.1/', 'javascript:alert(1)', 'https://me@x.org/', 'notaurl', 'http://a.internal/']) assert.equal(originOf({ url }), null, url); assert.equal(originOf({ url: 'https://doi.org/10.1000/ABC.1' }).key, originOf({ url: 'https://journal.com/doi/10.1000/abc.1?x=1' }).key); assert.ok(Object.values(KINDS).filter(k => !k.external).every(k => k.points === 0)); });

// ---- are two sources really two? ----
const add = (b, c, n, { basis, upstream, excerpt, url, stance = 'supports', kind = 'primary_record', at } = {}) => { const e = b.addEvidence({ claimId: c.id, stance, kind, excerpt: excerpt || `Entry ${n} in words of its own, number ${n * 31}`, source: { url: url || `https://s${n}.org/a` } }, me, at); b.verify(e.id, { basis, upstream }, me, at); return e; };
test('sites that retell one study count once, however the study is named', () => {
  for (const names of [['https://doi.org/10.1000/xyz.5', '10.1000/XYZ.5', 'https://journal.com/article/10.1000/xyz.5?ref=1'], ['reuters.com', 'https://www.reuters.com/world/a', 'site:reuters.com'], ['The 2019 Harvest Survey', 'the 2019 harvest survey.', '“The 2019 Harvest Survey”']]) {
    const b = new Brain(), c = b.addClaim({ text: 'Bees sleep at night' }, me); names.forEach((u, i) => add(b, c, i + 1, { basis: 'cites', upstream: u }));
    assert.equal(weigh(c).for.origins, 1, names[0]); assert.equal(status(c), 'open'); assert.match(why(c).parts[1].text, /same original source/);
  }
});
test('a retelling and the original it retells count once', () => { const b = new Brain(), c = b.addClaim({ text: 'Bees sleep' }, me); add(b, c, 1, { basis: 'own', url: 'https://lab.org/study' }); add(b, c, 2, { basis: 'cites', upstream: 'https://lab.org/study' }); assert.equal(weigh(c).for.origins, 1); add(b, c, 3, { basis: 'own' }); assert.equal(status(c), 'true'); });
test('fifty sources that don’t say where they have it from count as one', () => { const b = new Brain(), c = b.addClaim({ text: 'Bees sleep' }, me); for (let i = 1; i <= 50; i++) add(b, c, i, { basis: i % 2 ? 'unknown' : undefined }); assert.equal(weigh(c).for.origins, 1); assert.equal(status(c), 'open'); assert.match(why(c).line, /6 more points and 1 more separate source/); });
test('a source that repeats an AI chat is not outside evidence', () => { const b = new Brain(), c = b.addClaim({ text: 'Bees sleep' }, me), e = b.addEvidence({ claimId: c.id, stance: 'supports', kind: 'primary_record', excerpt: 'x', source: { url: 'https://s.org' } }, me); assert.throws(() => b.verify(e.id, { basis: 'cites', upstream: 'https://chatgpt.com/share/9' }, me), /AI chat/); assert.throws(() => b.verify(e.id, { basis: 'cites', upstream: ' ' }, me)); assert.throws(() => b.verify(e.id, { basis: 'trust me' }, me)); assert.equal(e.checked, null); });
test('a wrong check can be corrected for a day: it opens the claim again and never flips it', () => {
  const day = n => new Date(Date.UTC(2026, 0, 1) + n * 36e5).toISOString(), b = new Brain(), c = b.addClaim({ text: 'Bees sleep' }, me, day(0)), e = add(b, c, 1, { basis: 'own', at: day(0) }); const f = add(b, c, 2, { basis: 'own', at: day(1) }); for (const n of [3, 4, 5]) add(b, c, n, { basis: 'own', stance: 'against', at: day(2) });
  assert.equal(status(c), 'true'); assert.throws(() => b.verify(f.id, { ok: false }, m(), day(3))); assert.throws(() => b.verify(f.id, { ok: false }, me, day(26)), /24 hours/); assert.throws(() => b.verify(f.id, { basis: 'cites', upstream: 's1.org' }, me, day(26)), /24 hours/); assert.equal(status(c), 'true');
  b.verify(f.id, { basis: 'cites', upstream: 's1.org' }, me, day(20)); assert.equal(status(c), 'open'); assert.deepEqual(c.history.map(h => h.to), [true, null]); assert.ok(b.verifyChain()); assert.equal(c.evidence.length, 5);
});
test('a log from before the app asked about origins loads and weighs as it did', () => { const b = new Brain(), c = b.addClaim({ text: 'Bees sleep' }, me); for (const n of [1, 2]) add(b, c, n, { basis: null }); assert.equal(status(c), 'true'); assert.ok(b.log.filter(e => e.type === 'evidence.verify').every(e => !('basis' in e.data))); assert.equal(status(new Brain(JSON.parse(JSON.stringify(b.log))).list()[0]), 'true'); });
test('the same unusual figure in two sources is pointed out, and ordinary numbers are not', () => { const b = new Brain(), c = b.addClaim({ text: 'The river is long' }, me); add(b, c, 1, { basis: 'own', excerpt: 'It runs 6,412 km from source to sea' }); add(b, c, 2, { basis: 'own', excerpt: 'Total length given as 6412 kilometres in 1998' }); add(b, c, 3, { basis: 'own', excerpt: 'Surveyed in 1998, about 64 km wide' }); assert.deepEqual(kinship(c).map(k => k.figure), ['6412']); });
test('the reasons add up to the points, for random mixes of evidence', () => { let s = 5; const r = n => (s = (s * 1103515245 + 12345) % 2147483648) % n, K = Object.keys(KINDS).filter(k => k !== 'computation'); for (let t = 0; t < 150; t++) { const b = new Brain(), c = b.addClaim({ text: 'Mix ' + t + ' holds' }, me); for (let i = 0; i < 8; i++) { const e = b.addEvidence({ claimId: c.id, stance: r(4) ? 'supports' : 'against', kind: K[r(K.length)], excerpt: 'w'.repeat(1 + r(9)) + ' ' + i, source: { url: `https://h${r(6)}.org/` } }, me); if (r(5)) b.verify(e.id, { ok: !!r(6), basis: ['own', 'unknown', 'cites'][r(3)], upstream: `h${r(4)}.org` }, me); } const w = weigh(c), y = why(c), sum = x => y.parts.filter(p => p.side === x).reduce((a, p) => a + p.points, 0); assert.equal(sum('supports'), w.for.points); assert.equal(sum('against'), w.against.points); assert.equal(y.parts.length, 8); assert.ok(!/undefined|needs \./.test(JSON.stringify(y))); } });
test('new evidence can never open a settled claim, even when it ties its sources together', () => { const q = 'the long report says that the hive was quiet from dusk until the first light came', b = new Brain(), c = b.addClaim({ text: 'Bees sleep' }, me); add(b, c, 1, { basis: 'own', url: 'https://one.org/a' }); add(b, c, 2, { basis: 'own', excerpt: q }); assert.equal(status(c), 'true'); add(b, c, 3, { basis: 'cites', upstream: 'one.org', excerpt: q + ' again' }); assert.equal(weigh(c).for.origins, 1); assert.equal(status(c), 'true'); assert.equal(c.history.length, 1); });
test('printed sources that repeat one study count once, and ones that don’t say count as one', () => { for (const o of [{ basis: 'cites', upstream: 'The Hive Study' }, {}]) { const b = new Brain(), c = b.addClaim({ text: 'Bees sleep' }, me); for (const ref of ['Garden book, page 9', 'Farm weekly, May issue']) { const e = b.addEvidence({ claimId: c.id, stance: 'supports', kind: 'primary_record', excerpt: 'From ' + ref, source: { ref } }, me); b.verify(e.id, o, me); } assert.equal(weigh(c).for.origins, 1); assert.equal(status(c), 'open'); } });
