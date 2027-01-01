import test from 'node:test'; import assert from 'node:assert/strict'; import { createHash } from 'node:crypto';
import { Brain, weigh, status, overturnNeed, originOf, KINDS, claimId } from '../app/core/brain.js';
import { sha256 } from '../app/core/sha256.js'; import { runFormal } from '../app/core/check.js';
const me = { kind: 'human', name: 'Me' }, m = (model = 'model-x', provider = 'lab') => ({ kind: 'model', model, provider });
const ev = (b, c, stance, n, { kind = 'measurement', by = m(), ok = true, url } = {}) => { const e = b.addEvidence({ claimId: c.id, stance, kind, excerpt: `Reading number ${n}: value ${n * 7919 % 1000} units at station ${n} ${stance}`, source: { url: url || `https://site${n}.org/p` } }, by); if (ok) b.verify(e.id, { ok: true }, me); return e; };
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
  for (const u of ['https://one.com/a', 'https://two.com/b', 'https://three.com/c']) { const e = b.addEvidence({ claimId: c.id, stance: 'supports', kind: 'independent_report', excerpt: quote + (u.length % 2 ? ' today.' : '.'), source: { url: u } }, m()); b.verify(e.id, {}, me); }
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
