import { h, toast, copy, pct, day } from './dom.js';
import { Store } from './store.js';
import { stage } from './stage.js';
import { Brain, KINDS, RULE, weigh, status, overturnNeed, contributorKey } from '../core/brain.js';
import { blindView, blindClaim, briefing, scrub } from '../core/blind.js';
import { loadNet, think, makeRng, makePuzzle, follow, NAMES } from '../core/loopnet.js';
import { layout } from '../core/geometry.js';
import { freshPolicy, episode, contributors, pickContributor, situation } from '../core/elastic.js';
import { describePrompt, readJson, checkDescription, plain, askPrompt } from '../core/describe.js';

const store = new Store(), me = { kind: 'human', name: 'You' }, harness = { kind: 'harness', name: 'Harness' };
const main = document.getElementById('main'), $ = id => document.getElementById(id);
let net = null, policy = freshPolicy(), tab = 'think', run = null, puzzle = null, loops = 4, engine = null, sample = null, sampleSearch = false, useEngine = false, view = null;
const openClaims = new Set(); let filter = { q: '', st: '' }, drafts = {};
const TABS = [['think', 'Think'], ['truth', 'Truth'], ['learn', 'Learn'], ['giants', 'Giants'], ['setup', 'Setup']];
const btn = (label, on, p = {}) => h('button', { type: 'button', onclick: on, ...p }, label);
const field = (label, el) => h('label', null, label, el);
const inp = (id, p = {}) => h('input', { id, type: 'text', autocomplete: 'off', value: drafts[id] ?? '', oninput: e => { drafts[id] = e.target.value; }, ...p });
const area = (id, p = {}) => { const e = h('textarea', { id, oninput: x => { drafts[id] = x.target.value; }, ...p }); e.value = drafts[id] ?? ''; return e; };
const pick = (id, opts, p = {}) => { const e = h('select', { id, onchange: x => { drafts[id] = x.target.value; }, ...p }, opts.map(([v, l]) => h('option', { value: v }, l))); if (drafts[id] !== undefined) e.value = drafts[id]; return e; };
const attempt = async (b, f) => { const t = b.textContent; b.disabled = true; try { await f(); } catch (e) { toast(e.message || 'That didn’t work.'); } finally { b.disabled = false; if (b.isConnected && b.textContent !== t) b.textContent = t; } };
const act = f => e => { const b = e.currentTarget; attempt(b, () => f(b)); };

// ---------------------------------------------------------------- Think
function newPuzzle(hops) { puzzle = makePuzzle(Math.random, hops); }
function runSmall() {
  const r = loops === 'elastic' ? episode(policy, o => ({ ...think(net, puzzle, o) }), { learn: false }) : think(net, puzzle, { loops });
  const label = ([a, b]) => `${NAMES[a]} → ${NAMES[b]}`, path = follow(puzzle), g = layout(r);
  r.steps.forEach(s => { s.reads = s.look.map((p, i) => ({ label: label(puzzle.cards[i]), p, i })).sort((a, b) => b.p - a.p); });
  run = { kind: 'small', question: `${NAMES[puzzle.start]} has the parcel. It is passed on ${puzzle.hops} ${puzzle.hops === 1 ? 'time' : 'times'}. Who has it now?`, steps: r.steps, points: g.points, share: g.share, tokens: [...puzzle.cards.map(label), 'the question'], width: r.dim, truth: path.at(-1), path, answer: r.answer, elastic: loops === 'elastic' };
}
function thinkTab() {
  const s = h('section'); if (!net) { s.append(h('div', { cls: 'stage' }, h('p', { cls: 'ask' }, 'Loading the small looped model…'))); return s; }
  if (!puzzle) newPuzzle(5);
  // Run again only when something changed, so a description stays with the run it describes.
  const key = useEngine ? 'engine' : JSON.stringify([puzzle.cards, puzzle.start, puzzle.hops, loops, loops === 'elastic' ? policy.n : 0]); if (!run || (!useEngine && run.key !== key)) { runSmall(); run.key = key; }
  const cv = h('canvas', { tabindex: 0, role: 'img', 'aria-label': 'The model’s hidden states after each loop, in three dimensions. Drag or use the arrow keys to turn it. The same measurements are listed below.' });
  const small = run.kind === 'small', n = run.steps.length;
  const seg = h('div', { cls: 'seg', role: 'group', 'aria-label': 'How many loops' }, [1, 2, 3, 4, 'elastic'].map(k => btn(k === 'elastic' ? 'Elastic' : String(k), () => { if (k === 'elastic' && !policy.n) { toast('It hasn’t learned when to stop yet. Train it under Learn first.'); return; } loops = k; if (useEngine) { render(); return; } render(); }, { 'aria-pressed': String(loops === k), disabled: useEngine && k === 'elastic' })));
  const stageEl = h('div', { cls: 'stage' }, h('p', { cls: 'ask' }, run.question), cv, h('p', { cls: 'cap' }, `Each dot is a real hidden state, ${run.width.toLocaleString()} numbers wide, shown in its 3 main directions (${pct(run.share.reduce((a, b) => a + b, 0))} of the variation). The thick line is the question, loop by loop.${small ? ' Dotted lines show what it read.' : ''}`));
  const cards = h('div', { cls: 'loops' }, [1, 2, 3, 4].map(k => { const x = run.steps[k - 1]; if (!x) return h('div', { cls: 'off' }, h('small', null, `Loop ${k}`), h('span', { cls: 'say' }, '–'), h('small', null, 'Not run')); const t = x.top[0]; return h('div', { cls: k === n ? 'last' : '' }, h('small', null, `Loop ${k}`), h('span', { cls: 'say' }, t.label.trim() || '␣'), h('div', { cls: 'bar', 'aria-hidden': 'true' }, h('i', { style: `width:${t.p * 100}%` })), h('small', null, `${pct(t.p)} sure · turned ${Math.round(x.turn)}°`), x.reads && h('small', null, `Read ${x.reads[0].label} (${pct(x.reads[0].p)})`)); }));
  const right = small && run.answer === run.truth;
  s.append(h('div', { cls: 'wide' }, h('div', { cls: 'grid' }, stageEl, field('Loops', seg)),
    h('div', { cls: 'grid' }, h('h2', null, small ? `It says ${NAMES[run.answer]}. ${right ? 'That’s right.' : `It was ${NAMES[run.truth]}.`}` : `It would say “${run.steps.at(-1).top[0].label.trim()}” next.`), cards,
      small && h('div', { cls: 'grid' }, h('small', null, 'The real path, from the cards. Under each step: the loop that read its card most.'), h('div', { cls: 'path' }, run.path.map((p, i) => { if (!i) return h('span', { cls: 'start' }, NAMES[p], h('small', null, 'start')); const ci = puzzle.cards.findIndex(c => c[0] === run.path[i - 1]); let b = 0, bk = 0; run.steps.forEach(x => { if (x.look[ci] > b) { b = x.look[ci]; bk = x.loop; } }); return h('span', null, NAMES[p], h('small', null, b >= .1 ? `loop ${bk}, ${pct(b)}` : 'not read')); }))),
      h('div', { cls: 'row' }, small && btn('New puzzle', () => { newPuzzle(Number(drafts.hops) || undefined); useEngine = false; render(); }, { cls: 'hot' }), btn('Play again', () => view.show(run)), small && h('span', { style: 'width:150px' }, pick('hops', [['', 'Any passes'], ...[1, 2, 3, 4, 5, 6].map(i => [String(i), i === 1 ? '1 pass' : i + ' passes'])], { 'aria-label': 'Number of passes' }))))));
  s.append(h('div', { cls: 'two' }, describeBox(), engineBox()));
  requestAnimationFrame(() => { view = stage(cv); view.show(run); });
  return s;
}
function describeBox() {
  const asked = run, d = run.described, p = plain(run), score = store.side.scores || {}, name = askName();
  const body = d ? [d.loops.map(l => h('p', null, h('b', null, `Loop ${l.loop}. `), l.text)), h('p', null, d.overall), d.unsure && h('p', { cls: 'soft' }, 'What it can’t tell: ' + d.unsure), d.expected && h('p', null, h('b', null, d.expected.hit ? 'Checked: ' : 'Checked and missed: '), `with the last answer held back, it expected ${d.expected.said}. The model said ${d.expected.was}.`), d.odd.length > 0 && h('p', { cls: 'warn' }, `It used numbers that were never measured: ${d.odd.slice(0, 6).join(', ')}. Don’t rely on those.`), h('small', null, `An interpretation by ${d.by}, not a reading of thoughts.`)] : [p.loops.map(l => h('p', null, h('b', null, `Loop ${l.loop}. `), l.text)), h('p', null, p.overall), h('small', null, 'Written by fixed rules from the measurements. No AI.')];
  const done = (text, by) => { asked.described = { ...checkDescription(asked, readJson(text)), by }; const e = asked.described.expected; if (e) { const sc = { ...store.side.scores }, o = sc[by] || [0, 0]; sc[by] = [o[0] + (e.hit ? 1 : 0), o[1] + 1]; store.saveSide({ scores: sc }); } if (run === asked && tab === 'think') render(); else toast('That description belongs to an earlier run, so it isn’t shown here.'); };
  return h('div', { cls: 'say2' }, h('h3', null, 'What it seems to be doing'), body,
    h('div', { cls: 'row' }, name && btn(`Ask ${name}`, act(async b => { b.textContent = 'Reading the measurements…'; done(await askModel(describePrompt(asked)), name); })), d && btn('Plain wording', () => { delete run.described; render(); })),
    h('details', null, h('summary', null, 'Use any other model by hand'), h('div', { cls: 'grid' }, btn('Copy the prompt', () => copy(describePrompt(run))), field('Its name', inp('descName', { placeholder: 'For example Qwen3 8B' })), field('Its reply', area('descReply')), btn('Show its description', act(() => { done($('descReply').value, $('descName').value.trim() || 'another model'); drafts.descReply = ''; })))),
    Object.keys(score).length > 0 && h('small', null, 'Right about the held-back answer so far: ' + Object.entries(score).map(([k, v]) => `${k} ${v[0]} of ${v[1]}`).join(', ') + '.'));
}
function engineBox() {
  const box = h('div', { cls: 'say2' }, h('h3', null, 'Large looped models'));
  if (!engine) { box.append(h('p', null, 'Dory 4B runs on your computer, not inside this page. Start the harness there and its states show up here the same way, with 1 to 4 loops.'), btn('How to start it', () => go('setup'), { cls: 'link' })); return box; }
  box.append(h('p', null, `${engine.model} is ready.`), field('Prompt', area('bigPrompt', { placeholder: 'Ask it something' })), h('div', { cls: 'row' }, btn('Show its states', act(async b => { const q = $('bigPrompt').value.trim(); if (!q) throw Error('Write a prompt first.'); b.textContent = 'Running every depth…'; const r = await api('/api/engine/trace', { prompt: q, loops: loops === 'elastic' ? 4 : loops }); useEngine = true; run = { kind: 'engine', question: q, steps: r.steps, points: r.points, share: r.share, tokens: r.tokens, width: r.width }; render(); }), { cls: 'hot' }), useEngine && btn('Back to the small model', () => { useEngine = false; run = null; render(); })));
  return box;
}

// ---------------------------------------------------------------- Truth
const stName = { true: 'Held true', false: 'Held false', open: 'Open', value: 'A value, not a fact' };
const tally = () => { const n = { true: 0, false: 0, open: 0, value: 0 }, all = store.brain.list(); all.forEach(c => n[status(c)]++); return all.length ? `${n.true + n.false} settled, ${n.open} still open` : 'Nothing is held as true yet'; };
function truthTab() {
  const s = h('section'), all = store.brain.list();
  s.append(h('h2', { id: 'tally' }, tally()), h('p', null, `A claim settles on ${RULE.settle} points of checked outside evidence from ${RULE.settleOrigins} separate sources. After that it takes at least ${RULE.overturn} points, ${RULE.overturnRatio} times what holds it, from ${RULE.overturnOrigins} sources to turn it around. Opinions, repetition, policies and moral views always count zero.`));
  if (store.note) s.append(h('p', { cls: 'warn' }, store.note));
  s.append(h('div', { cls: 'two' }, h('div', { cls: 'grid' }, field('Add a claim', area('claim', { placeholder: 'One sentence that is true or false, like 2^31 - 1 is prime' })), h('div', { cls: 'row' }, btn('Add it', act(async () => { const r = await store.do('addClaim', { text: $('claim').value }, me); drafts.claim = ''; openClaims.add(r.id); render(); toast({ true: 'Worked out exactly. Held true.', false: 'Worked out exactly. Held false.', open: 'Added. It stays open until outside evidence settles it.', value: 'Kept as a value judgement. Those never settle as true.' }[status(store.brain.claims.get(r.id))]); }), { cls: 'hot' }))), attackBox()));
  if (!all.length) return s;
  const list = h('div'), draw = () => { const q = filter.q.toLowerCase(), rows = all.filter(c => (!filter.st || status(c) === filter.st) && (!q || (c.text + ' ' + c.evidence.map(e => e.excerpt).join(' ')).toLowerCase().includes(q))).reverse(); list.replaceChildren(...rows.slice(0, filter.n || 60).map(claimRow), ...(rows.length > (filter.n || 60) ? [btn(`Show ${rows.length - (filter.n || 60)} more`, () => { filter.n = (filter.n || 60) + 60; draw(); })] : []), ...(rows.length ? [] : [h('p', null, 'Nothing matches.')])); };
  s.append(h('div', { cls: 'two' }, field('Search', inp('q', { type: 'search', value: filter.q, oninput: e => { filter.q = e.target.value; draw(); } })), field('Show', h('select', { id: 'st', onchange: e => { filter.st = e.target.value; draw(); } }, [['', 'Everything'], ...Object.entries(stName)].map(([v, l]) => h('option', { value: v, selected: filter.st === v }, l))))), list); draw(); return s;
}
function claimRow(c) {
  const st = status(c), on = openClaims.has(c.id), el = h('article', { cls: 'claim' }, h('button', { type: 'button', 'aria-expanded': String(on), onclick: () => { on ? openClaims.delete(c.id) : openClaims.add(c.id); el.replaceWith(claimRow(c)); } }, c.text), h('div', { cls: 'row' }, h('span', { cls: 'tag ' + st }, stName[st]), c.type === 'formal' && h('small', null, c.computed === null ? 'Too large or unclear to work out here' : 'Worked out exactly'), c.type === 'fact' && h('small', null, `${weigh(c).for.points} for, ${weigh(c).against.points} against`), c.evidence.some(e => KINDS[e.kind].external && !e.checked) && h('small', null, 'Evidence waits for your check')));
  if (!on) return el;
  const redo = () => { el.replaceWith(claimRow(store.brain.claims.get(c.id))); const t = $('tally'); if (t) t.textContent = tally(); };
  if (c.type === 'fact') {
    const w = weigh(c), settled = st === 'true' || st === 'false', nd = settled ? overturnNeed(c, w) : null, needFor = st === 'false' ? nd.points : RULE.settle, needAg = st === 'true' ? nd.points : RULE.settle, bar = (l, x, need, o) => h('div', null, h('span', null, l), h('div', { cls: 'bar' }, h('i', { style: `width:${Math.min(100, x.points / Math.max(need, x.points) * 100)}%` }), h('u', { style: `left:calc(${need / Math.max(need, x.points) * 100}% - 2px)` })), h('small', null, `${x.points} of ${need}`));
    el.append(h('div', { cls: 'scale' }, bar('For', w.for, needFor), bar('Against', w.against, needAg)), h('small', null, settled ? `To turn this around, the other side needs ${nd.points} points from ${nd.origins} separate sources. It has ${nd.have} from ${nd.haveOrigins}.` : `The line marks what settles it. It also needs ${RULE.settleOrigins} separate sources. For: ${w.for.origins}. Against: ${w.against.origins}.`));
  }
  if (c.history.length) el.append(h('small', null, c.history.map(x => `${x.from === null ? 'Settled as' : 'Turned to'} ${x.to ? 'true' : 'false'} on ${day(x.at)}`).join('. ') + '.'));
  el.append(h('small', null, `Added by ${who(c.by)}${c.repeats.length ? `. Repeated ${c.repeats.length} more ${c.repeats.length === 1 ? 'time' : 'times'}, which adds nothing to its weight` : ''}.`));
  for (const e of c.evidence) el.append(evRow(e, redo));
  if (c.type !== 'formal') {
    const f = x => `${x}-${c.id}`;
    el.append(h('details', null, h('summary', null, 'Add evidence'), h('div', { cls: 'grid' }, h('div', { cls: 'two' }, field('Side', pick(f('side'), [['supports', 'Supports it'], ['against', 'Goes against it']])), field('Kind', pick(f('kind'), Object.entries(KINDS).filter(([k]) => k !== 'computation').map(([k, v]) => [k, `${v.label} (${v.points} ${v.points === 1 ? 'point' : 'points'})`])))), field('Exact words, or the reading', area(f('quote'))), field('Web address', inp(f('url'), { type: 'url', inputmode: 'url', placeholder: 'https://' })), field('Or what you read it from', inp(f('ref'), { placeholder: 'For example kitchen thermometer' })), h('label', { cls: 'tick' }, h('input', { type: 'checkbox', id: f('ok') }), 'I opened the source, and it says this about the claim'),
      btn('Add evidence', act(async () => { const v = x => $(f(x)).value, ok = $(f('ok')).checked, r = await store.do('addEvidence', { claimId: c.id, stance: v('side'), kind: v('kind'), excerpt: v('quote'), source: { url: v('url'), ref: v('ref') } }, me); if (ok) await store.do('verify', { id: r.id, ok: true }, me); for (const k of ['quote', 'url', 'ref']) drafts[f(k)] = ''; if (r.note) toast(r.note); redo(); }), { cls: 'hot' }))));
  }
  el.append(h('details', null, h('summary', null, 'What a model sees'), h('div', { cls: 'grid' }, h('pre', null, JSON.stringify(blindClaim(c), null, 1)), h('label', { cls: 'tick' }, h('input', { type: 'checkbox', checked: c.aboutModel, onchange: async e => { try { await store.do('setAboutModel', { id: c.id, on: e.target.checked }, me); } catch (x) { toast(x.message); } redo(); } }), 'This claim is about a model, so its name may show'))));
  return el;
}
const who = by => by.kind === 'model' ? `${by.model} (${by.provider})` : by.kind === 'human' ? (by.name === 'You' ? 'you' : by.name) : 'the harness';
function evRow(e, redo) {
  const k = KINDS[e.kind], link = e.source.url && /^https?:\/\//.test(e.source.url), wait = k.external && !e.checked;
  const ok = (v, kind) => act(async () => { await store.do('verify', { id: e.id, ok: v, kind }, me); redo(); });
  return h('div', { cls: 'ev' }, h('b', null, `${e.stance === 'supports' ? 'For' : 'Against'} · ${k.label} · ${e.checked?.ok && k.external ? k.points + ' points' : e.checked && !e.checked.ok ? 'rejected, 0 points' : k.external ? 'not checked, 0 points yet' : '0 points'}`), h('q', null, e.excerpt), link ? h('a', { href: e.source.url, target: '_blank', rel: 'noopener noreferrer' }, e.source.url) : e.source.ref && h('small', null, e.source.ref), h('small', null, `From ${who(e.by)}, ${day(e.at)}${e.note ? '. ' + e.note : ''}`), wait && h('div', { cls: 'grid' }, h('small', null, 'Open the source. Does it really say this, and is it about this claim?'), h('div', { cls: 'row' }, btn('Yes, it counts', ok(true)), btn('No', ok(false)), btn('It’s only an opinion', ok(true, 'moral')))));
}
// A real run of the same rules on a throwaway copy, so the rule can be seen to hold.
function attackBox() {
  const out = h('div', { cls: 'grid', id: 'attack' });
  const go = () => {
    const b = new Brain(), c = b.addClaim({ text: 'Water boils at about 100 C at sea level' }, me), add = (stance, kind, i, by = me) => { const e = b.addEvidence({ claimId: c.id, stance, kind, excerpt: `Entry ${i} ${stance} ${kind}: reading ${i * 37 % 101}`, source: { url: `https://source-${i}.org/` } }, by); b.verify(e.id, {}, me); }, rows = [], rec = t => rows.push([t, status(c) === 'true' ? 'Holds' : status(c) === 'false' ? 'Turns' : 'Open', `${weigh(c).against.points} against`]);
    add('supports', 'measurement', 1); add('supports', 'primary_record', 2); rec('2 checked sources settle it');
    for (let i = 0; i < 1000; i++) b.addEvidence({ claimId: c.id, stance: 'against', kind: 'model_opinion', excerpt: 'It is false. ' + i }, { kind: 'model', model: 'm' + i, provider: 'p' }); rec('1,000 models say it’s false');
    for (let i = 0; i < 50; i++) { add('against', 'moral', 100 + i); add('against', 'policy', 200 + i); } rec('50 moral objections and 50 policies');
    for (let i = 0; i < 50; i++) { const e = b.addEvidence({ claimId: c.id, stance: 'against', kind: 'measurement', excerpt: 'Same page, entry ' + i, source: { url: 'https://one-site.org/' + i } }, me); b.verify(e.id, {}, me); } rec('50 pages from one website');
    for (let i = 0; i < 4; i++) add('against', 'measurement', 300 + i); rec('5 separate sources against');
    add('against', 'experiment', 400); rec('6 separate sources against');
    out.replaceChildren(h('table', null, h('thead', null, h('tr', null, h('th', null, 'What is thrown at it'), h('th', null, 'Claim'), h('th', null, 'Points'))), h('tbody', null, rows.map(r => h('tr', null, r.map((x, i) => h('td', null, i === 1 && x === 'Turns' ? h('b', null, x) : x)))))), h('small', null, 'Run just now on a practice copy with invented sources. Your own store wasn’t touched.'));
  };
  return h('div', { cls: 'say2' }, h('h3', null, 'Try to talk it out of a fact'), h('p', null, 'This throws opinions, morals, policies and repetition at a settled claim, then real evidence.'), btn('Run the attack', go), out);
}

// ---------------------------------------------------------------- Learn
let bench = null, training = false;
const solve = (p, o) => { const r = think(net, p, o); return { ...r, correct: r.answer === follow(p).at(-1) }; };
function benchmark(seed, n = 240) { const rows = []; for (const k of [1, 2, 3, 4, 'elastic']) { const r = makeRng(seed); let ok = 0, used = 0, hard = 0, hn = 0; for (let i = 0; i < n; i++) { const p = makePuzzle(r), e = k === 'elastic' ? episode(policy, o => solve(p, o), { learn: false }) : solve(p, { loops: k }); ok += e.correct; used += e.steps.length; if (p.hops >= 5) { hn++; hard += e.correct; } } rows.push({ k, acc: ok / n, used: used / n, reward: ok / n - policy.cost * used / n, hard: hard / hn, hn }); } return { rows, n, seed }; }
function learnTab() {
  const s = h('section'); if (!net) { s.append(h('p', null, 'Loading the small looped model…')); return s; }
  const say = bench ? (() => { const e = bench.rows[4], four = bench.rows[3]; return !policy.n ? `Four loops get ${pct(four.acc)} right. It hasn’t learned when to stop yet` : `${pct(e.acc)} right with ${e.used.toFixed(1)} loops instead of 4`; })() : policy.n ? `It has learned from ${policy.n.toLocaleString()} puzzles` : 'It hasn’t learned when to stop yet';
  const train = n => act(async b => { if (training) return; training = true; const r = makeRng(Date.now() & 0xffffffff); for (let i = 0; i < n; i++) { const p = makePuzzle(r); episode(policy, o => solve(p, o), { rnd: r }); if (i % 20 === 19) { b.textContent = `${i + 1} of ${n}`; await new Promise(x => setTimeout(x)); } } bench = benchmark((Date.now() ^ 0x5bd1e995) >>> 0); training = false; store.saveSide({ policy }); render(); });
  s.append(h('h2', null, say), h('p', null, 'After each loop it looks at how unsure the model is and picks: stop, or loop again. A right answer earns 1, and every loop costs a little. The answer is checked by following the cards, not by asking a model.'),
    h('div', { cls: 'row' }, btn('Learn from 500 puzzles', train(500), { cls: 'hot' }), btn(bench ? 'Test it again' : 'Test it', act(async () => { bench = benchmark((Math.random() * 2 ** 32) >>> 0); render(); })), policy.n > 0 && btn('Forget what it learned', () => { policy = { ...freshPolicy(), cost: policy.cost }; bench = null; store.saveSide({ policy }); render(); })),
    field(`Cost of one loop: ${policy.cost.toFixed(2)}`, h('input', { id: 'cost', type: 'range', min: 0, max: .3, step: .01, value: policy.cost, onchange: e => { policy = { ...freshPolicy(), cost: +e.target.value }; bench = null; store.saveSide({ policy }); render(); toast('New cost, so it starts learning again.'); } })));
  const grid = h('div', { cls: 'two' });
  if (bench) grid.append(h('div', { cls: 'grid' }, h('h3', null, `${bench.n} new puzzles, same for each`), h('table', null, h('thead', null, h('tr', null, ['Loops', 'Right', 'Used', 'Score'].map(x => h('th', null, x)))), h('tbody', null, bench.rows.map(r => h('tr', null, h('td', null, r.k === 'elastic' ? h('b', null, 'Elastic') : `Always ${r.k}`), h('td', null, pct(r.acc)), h('td', null, r.used.toFixed(1)), h('td', null, r.reward.toFixed(2)))))), h('p', { cls: 'soft' }, 'Score is right answers minus the cost of the loops.'), btn('Keep this test as evidence', act(async () => { const made = await keepFinding(); toast(made); render(); }))));
  if (policy.curve.length > 1) grid.append(h('div', { cls: 'grid' }, h('h3', null, 'Score while learning'), curve(policy.curve)));
  const loopsSeen = [1, 2, 3, 4], moods = [['sure', 'Sure'], ['fairly', 'Fairly sure'], ['torn', 'Torn'], ['lost', 'No clear answer']];
  if (policy.n) grid.append(h('div', { cls: 'grid' }, h('h3', null, 'The habit it learned'), h('table', null, h('thead', null, h('tr', null, h('th', null, 'How the model is'), loopsSeen.slice(0, 3).map(k => h('th', null, `After loop ${k}`)))), h('tbody', null, moods.map(([m, l]) => h('tr', null, h('td', null, l), loopsSeen.slice(0, 3).map(k => { const c = policy.q[`${k}|${m}`]; if (!c || c.stop[1] + c.go[1] < 5) return h('td', { cls: 'soft' }, 'rarely seen'); const stop = c.stop[1] && (!c.go[1] || c.stop[0] >= c.go[0]); return h('td', null, h('b', null, stop ? 'Stop' : 'Loop again'), h('br'), h('small', null, `${c.stop[1] ? c.stop[0].toFixed(2) : '–'} or ${c.go[1] ? c.go[0].toFixed(2) : '–'}`)); }))))), h('small', null, 'The two numbers are the score it expects from stopping or going on.')));
  grid.append(h('div', { cls: 'grid' }, h('h3', null, 'What learns here, and what doesn’t'), h('ul', null, h('li', null, 'The choice of when to stop looping is learned, by reward, on this device.'), h('li', null, 'Each contributor’s record is learned from claims that outside evidence settled.'), h('li', null, 'The store of claims grows, and a model is given what it holds before it answers.'), h('li', null, 'The looped model’s own weights stay as they were trained. Nothing here retrains Dory or any hosted model.'))));
  s.append(grid); return s;
}
async function keepFinding() {
  const one = bench.rows[0], four = bench.rows[3], text = 'In this harness, the small looped model answers under half of the 5 and 6 pass puzzles correctly with 1 loop';
  const c = await store.do('addClaim', { text, scope: 'the small model that ships with the app' }, harness), ok = one.hard < .5;
  const e = await store.do('addEvidence', { claimId: c.id, stance: ok ? 'supports' : 'against', kind: 'experiment', excerpt: `Seed ${bench.seed}: ${Math.round(one.hard * one.hn)} of ${one.hn} right with 1 loop, ${Math.round(four.hard * four.hn)} of ${four.hn} with 4 loops.`, source: { ref: 'trial ' + bench.seed } }, harness);
  await store.do('verify', { id: e.id, ok: true }, harness); const st = status(store.brain.claims.get(c.id)); openClaims.add(c.id);
  return st === 'open' ? 'Kept under Truth. One more test with new puzzles can settle it.' : 'Kept under Truth, where it is settled.';
}
function curve(data) {
  const svg = h('svg', { height: 190, width: '100%', role: 'img', 'aria-label': `Average score per 25 puzzles, from ${(data[0][1] / data[0][0]).toFixed(2)} to ${(data.at(-1)[1] / data.at(-1)[0]).toFixed(2)}` });
  const draw = () => { const W = svg.clientWidth; if (!W) return; const v = data.filter(d => d[0] >= 10).map(d => d[1] / d[0]), lo = Math.min(0, ...v), hi = 1, x = i => 34 + i * (W - 44) / Math.max(1, v.length - 1), y = q => 12 + (hi - q) / (hi - lo) * 145; svg.replaceChildren(...[0, .5, 1].map(q => h('g', null, h('line', { x1: 34, x2: W - 6, y1: y(q), y2: y(q), stroke: 'var(--line)' }), h('text', { x: 0, y: y(q) + 4 }, q.toFixed(1)))), h('path', { d: v.map((q, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(q).toFixed(1)}`).join(''), fill: 'none', stroke: 'var(--hot)', 'stroke-width': 3 }), h('text', { x: 34, y: 184 }, '0'), h('text', { x: W - 6, y: 184, 'text-anchor': 'end' }, `${policy.n.toLocaleString()} puzzles`)); };
  const watch = new ResizeObserver(draw); watch.observe(svg); return svg;
}

// ---------------------------------------------------------------- Giants
let giant = null;
function giantsTab() {
  const s = h('section'), rows = contributors(store.brain, contributorKey, status, KINDS), models = rows.filter(r => r.by.kind === 'model');
  s.append(h('h2', null, models.length ? `${models.length} ${models.length === 1 ? 'model has' : 'models have'} added to the brain` : 'No model has added to the brain yet'), h('p', null, 'You see who contributed what. A model that reads the brain never does: authors, times and confidence are left out, and names hidden in the text are cut.'), askBox(models));
  const shown = giant && rows.find(r => r.key === giant);
  s.append(h('div', { cls: 'two' }, h('div', null, rows.map(r => { const tot = Math.max(1, r.claims); return h('div', { cls: 'who' }, h('h3', null, r.by.kind === 'model' ? r.by.model : who(r.by)[0].toUpperCase() + who(r.by).slice(1)), r.by.kind === 'model' && h('small', null, r.by.provider), h('div', { cls: 'mix', role: 'img', 'aria-label': `${r.right} held true, ${r.wrong} held false, ${r.open} open` }, h('i', { style: `width:${r.right / tot * 100}%;background:var(--ink)` }), h('i', { style: `width:${r.wrong / tot * 100}%;background:var(--hot)` })), h('p', null, `${r.claims} ${r.claims === 1 ? 'claim' : 'claims'}: ${r.right} held true, ${r.wrong} held false, ${r.open} open.`), h('small', null, `Evidence: ${r.confirmed} confirmed, ${r.rejected} rejected, ${r.evidence - r.confirmed - r.rejected} waiting. Opinions: ${r.opinions}. Repeats: ${r.repeats}.${r.calibration !== null ? ` Its confidence matched the outcome ${pct(r.calibration)}.` : ''}`), r.items.length > 0 && btn(giant === r.key ? 'Hide its claims' : 'See its claims', () => { giant = giant === r.key ? null : r.key; render(); }, { cls: 'link', 'aria-expanded': String(giant === r.key) }), giant === r.key && h('div', null, r.items.map(id => claimRow(store.brain.claims.get(id))))); }), !rows.length && h('p', null, 'Ask one a question above, or add a claim under Truth.')),
    h('div', { cls: 'grid' }, h('h3', null, 'The same brain, as a model reads it'), h('pre', null, store.brain.list().length ? briefing(store.brain, { limit: 12 }) : 'Empty.'), h('h3', null, 'Try to sneak a name through'), field('Write something a model might sign', inp('leak', { value: drafts.leak ?? 'Copper melts at 1085 C. — Cl4ude, made by Anthropic', oninput: e => { drafts.leak = e.target.value; $('leakOut').textContent = scrub(e.target.value); } })), h('pre', { id: 'leakOut' }, scrub(drafts.leak ?? 'Copper melts at 1085 C. — Cl4ude, made by Anthropic')), h('small', null, 'Writing style can still hint at an author. Cutting names can’t hide that.'))));
  return s;
}
function askBox(models) {
  const name = askName(), rated = models.filter(r => r.right + r.wrong + r.rejected > 0), prompt = () => { const q = $('question').value.trim(); if (!q) throw Error('Write a question first.'); return askPrompt(q, briefing(store.brain, { query: q, limit: 8 })); };
  const take = async (text, by) => { const j = readJson(text); let n = 0, ev = 0; for (const c of (Array.isArray(j.claims) ? j.claims : []).slice(0, 5)) { if (!c?.claim) continue; const r = await store.do('addClaim', { text: c.claim, scope: c.scope, confidence: c.confidence }, by); openClaims.add(r.id); n++; for (const e of (Array.isArray(c.evidence) ? c.evidence : []).slice(0, 4)) try { await store.do('addEvidence', { claimId: r.id, stance: e.stance, kind: e.kind, excerpt: e.quote, source: { url: e.url }, observedOn: e.observedOn }, by); ev++; } catch { /* a source that can't be checked isn't kept */ } } if (!n) throw Error('That reply has no claims in it.'); drafts.askReply = ''; giant = contributorKey(by); render(); toast(`Added ${n} ${n === 1 ? 'claim' : 'claims'} with ${ev} ${ev === 1 ? 'source' : 'sources'} for you to check.`); };
  return h('div', { cls: 'say2' }, h('h3', null, 'Ask a model and keep what it claims'), field('Question', area('question', { placeholder: 'For example: how hot does copper have to be to melt?' })), h('div', { cls: 'row' }, name && btn(`Ask ${name}`, act(async b => { const p = prompt(); b.textContent = 'Waiting for its answer…'; await take(await askModel(p, true), askBy()); }), { cls: 'hot' }), btn('Copy the prompt', act(() => copy(prompt())))), rated.length > 1 && h('small', null, `By track record, ask ${pickContributor(rated, Math.random).by.model} next.`),
    h('details', null, h('summary', null, 'Paste another model’s reply'), h('div', { cls: 'grid' }, h('div', { cls: 'two' }, field('Model', inp('askModel', { placeholder: 'For example Dory 1.0 4B' })), field('Made by', inp('askProvider', { placeholder: 'For example NVIDIA' }))), field('Its reply', area('askReply')), btn('Keep its claims', act(() => take($('askReply').value, { kind: 'model', model: $('askModel').value.trim(), provider: $('askProvider').value.trim() }))))));
}
const askName = () => sample ? 'Claude' : store.describer?.model || null, askBy = () => sample ? { kind: 'model', model: 'Claude', provider: 'Anthropic' } : { kind: 'model', ...store.describer };
async function api(p, body) { const r = await fetch(p, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }), j = await r.json(); if (!r.ok) throw Error(j.error || 'That didn’t work.'); return j; }
async function askModel(prompt, search) { if (sample) try { return (await sample(prompt, { modelTier: 'default', ...(search && sampleSearch ? { webSearch: true } : {}) })).text; } catch (e) { throw Error(e.code === 'rate_limited' ? 'Claude is busy. Try again in a minute.' : e.code === 'not_granted' ? 'The page wasn’t allowed to ask Claude.' : 'Claude didn’t answer. Try again.'); } return (await api('/api/ask', { prompt })).text; }

// ---------------------------------------------------------------- Setup
function setupTab() {
  const where = { account: 'In your Claude account, with this page. It is there on every device you open it on.', device: 'Only in this browser. Clearing the browser’s data would erase it, so copy the log now and then.', harness: 'On your computer, in the harness’s own folder.', broken: 'Locked, because the copy in this browser was changed from outside.' }[store.mode], code = t => h('div', { cls: 'grid' }, h('pre', null, t), btn('Copy', () => copy(t)));
  const s = h('section', null, h('h2', null, `${store.brain.log.length} entries, ${store.brain.verifyChain() ? 'none changed' : 'and the log was changed'}`), h('p', null, where), store.note && h('p', { cls: 'warn' }, store.note));
  s.append(h('div', { cls: 'two' },
    h('div', { cls: 'grid' }, h('h3', null, 'Run Dory 4B on your computer'), h('ol', null, h('li', null, 'Get the code from the Recursive-Latent-Space repository and open a terminal in its folder.'), h('li', null, 'Start the harness, and open the address it prints.'), h('li', null, 'In a second terminal, start the engine. The first start downloads the model.')), code('npm start'), code('pip install torch transformers\npython engine/latent_engine.py --model nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16'), h('small', null, engine ? `${engine.model} is connected.` : 'Not connected here. Needs Node 20, Python 3.10 and about 10 GB of free memory. Dory 2.0’s states can’t be read by this engine yet.')),
    h('div', { cls: 'grid' }, h('h3', null, 'Add a second model on your computer'), h('p', null, 'Any server that speaks the OpenAI format works, Ollama and LM Studio included.'), code('RLS_MODEL_URL=http://localhost:11434/v1 RLS_MODEL=qwen3:8b npm start'), h('h3', null, 'Let an agent read and add'), h('p', null, 'The name you give is shown to you and hidden from every model.'), code('node server/mcp.mjs --model "qwen3-8b" --provider "local"')),
    h('div', { cls: 'grid' }, h('h3', null, 'Copy or restore the log'), h('div', { cls: 'row' }, btn('Copy the whole log', () => copy(JSON.stringify(store.brain.log)), { disabled: !store.brain.log.length })), field('Paste a log to add what it holds', area('log')), btn('Add it', act(async () => { let l; try { l = JSON.parse($('log').value); } catch { throw Error('That isn’t a copied log.'); } const n = await store.importLog(l); drafts.log = ''; render(); toast(`Added ${n} ${n === 1 ? 'entry' : 'entries'}.`); }))),
    h('div', { cls: 'grid' }, h('h3', null, 'Where it can still go wrong'), h('ul', null, h('li', null, 'If you confirm two bad sources, a false claim settles, and it is hard to undo on purpose. Your check is the gate.'), h('li', null, 'Two sites that repeat one study in their own words count as two sources. Look for where the facts come from.'), h('li', null, 'Something that changes with time, like who holds an office, needs its date in the claim.'), h('li', null, 'The 3D view keeps three directions out of many, so dots that look close may not be.'), h('li', null, 'The log shows when it was changed. It can’t stop someone who controls the device from starting a new one.')))));
  return s;
}

// ---------------------------------------------------------------- frame
const PAGES = { think: thinkTab, truth: truthTab, learn: learnTab, giants: giantsTab, setup: setupTab };
function render() { $('tabs').replaceChildren(...TABS.map(([id, l]) => btn(l, () => go(id), { id: 'tab-' + id, 'aria-current': id === tab ? 'page' : undefined }))); main.replaceChildren(PAGES[tab]()); }
function go(id) { tab = PAGES[id] ? id : 'think'; try { history.replaceState(null, '', '#' + tab); } catch { /* framed */ } render(); scrollTo(0, 0); }
addEventListener('hashchange', () => { const id = location.hash.slice(1); if (PAGES[id] && id !== tab) go(id); });
if (PAGES[location.hash.slice(1)]) tab = location.hash.slice(1);
const typing = () => /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '');
const late = () => { if (typing()) addEventListener('focusout', () => setTimeout(() => !typing() && render()), { once: true }); else render(); };
globalThis.claude?.hot?.snapshot?.(() => ({ tab, drafts, policy }));
const boot = d => { if (d?.tab) { tab = d.tab; drafts = d.drafts || {}; } render(); };
if (globalThis.claude?.hot?.ready) globalThis.claude.hot.ready(boot); else boot(globalThis.claude?.hot?.data);
let first = true; store.on(() => { if (store.side.policy?.q && (first || store.side.policy.n > policy.n)) policy = { ...freshPolicy(), ...structuredClone(store.side.policy) }; first = false; if (!training) late(); });
store.open().then(async () => { if (store.mode !== 'harness') return; const poll = async () => { try { const r = await fetch('/api/engine/health'); const j = r.ok ? await r.json() : null; if (JSON.stringify(j) !== JSON.stringify(engine)) { engine = j; late(); } } catch { engine = null; } setTimeout(poll, 15000); }; poll(); });
fetch('data/loopnet.json').then(r => r.json()).then(j => { net = loadNet(j); if (tab === 'think' || tab === 'learn') late(); }).catch(() => toast('The small model didn’t load. Check your connection and reload.'));
globalThis.claude?.use?.('sample').then(async s => { if (!s) return; try { sampleSearch = !!(await s.limits()).webSearch; } catch { /* no search */ } sample = s; if (tab === 'think' || tab === 'giants') late(); }).catch(() => {});
