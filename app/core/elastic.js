// What the harness learns by doing. Two small learners, both plain reinforcement from checked outcomes:
//  1. when to stop looping (one value per situation and choice, updated from reward)
//  2. which contributor to ask next (a running count of claims that outside evidence later settled)
// The looped model's own weights never change here.
export const freshPolicy = () => ({ v: 1, q: {}, n: 0, cost: 0.05, curve: [] });

/** What the learner may look at: the latent signals after a loop. Never the number of hops, and never the answer. */
export const situation = s => `${s.loop}|${s.entropy < 0.15 ? 'sure' : s.entropy < 0.8 ? 'fairly' : s.entropy < 2.2 ? 'torn' : 'lost'}`;
const cell = (p, s) => p.q[s] || (p.q[s] = { stop: [0, 0], go: [0, 0] });
export const choose = (p, s, rnd, explore) => { const c = cell(p, s); if (rnd && rnd() < explore) return rnd() < 0.5 ? 'stop' : 'go'; if (!c.stop[1] && !c.go[1]) return 'go'; if (!c.stop[1]) return rnd ? 'stop' : 'go'; if (!c.go[1]) return rnd ? 'go' : 'stop'; return c.stop[0] >= c.go[0] ? 'stop' : 'go'; };

/** One puzzle: choose loop by loop, get the answer checked, move each choice's value toward the reward it led to. */
export function episode(p, runWith, { rnd, learn = true, maxLoops = 4 } = {}) {
  const trail = [], explore = learn ? Math.max(0.05, 0.5 * Math.exp(-p.n / 150)) : 0;
  const run = runWith({ loops: maxLoops, stop: step => { const s = situation(step), a = choose(p, s, learn ? rnd : null, explore); trail.push([s, a]); return a === 'stop'; } });
  const used = run.steps.length, reward = (run.correct ? 1 : 0) - p.cost * used;
  if (learn) { for (const [s, a] of trail) { const c = cell(p, s)[a]; c[1]++; c[0] += (reward - c[0]) / Math.min(c[1], 200); } p.n++; const b = p.curve.at(-1); if (!b || b[0] >= 25) p.curve.push([1, reward, run.correct ? 1 : 0, used]); else { b[0]++; b[1] += reward; b[2] += run.correct ? 1 : 0; b[3] += used; } if (p.curve.length > 200) p.curve.shift(); }
  return { ...run, used, reward, trail };
}

const gamma = (a, r) => { if (a < 1) return gamma(a + 1, r) * Math.pow(r() || 1e-9, 1 / a); const d = a - 1 / 3, c = 1 / Math.sqrt(9 * d); for (;;) { let x, v; do { x = Math.sqrt(-2 * Math.log(r() || 1e-9)) * Math.cos(2 * Math.PI * r()); v = 1 + c * x; } while (v <= 0); v **= 3; if (Math.log(r() || 1e-9) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v; } };
/** Track records, for people only. Judged by what outside evidence settled, never by what other models thought. */
export function contributors(brain, keyOf, statusOf, kinds) {
  const m = new Map(), get = by => { const k = keyOf(by); if (!m.has(k)) m.set(k, { key: k, by, claims: 0, right: 0, wrong: 0, open: 0, repeats: 0, evidence: 0, confirmed: 0, rejected: 0, opinions: 0, brier: [], first: null, last: null, items: [] }); return m.get(k); };
  const seen = (r, at) => { if (!r.first || at < r.first) r.first = at; if (!r.last || at > r.last) r.last = at; };
  for (const c of brain.list()) {
    const r = get(c.by), st = statusOf(c); r.claims++; r.items.push(c.id); seen(r, c.at);
    if (st === 'true') r.right++; else if (st === 'false') r.wrong++; else r.open++;
    for (const x of [{ by: c.by, confidence: c.confidence }, ...c.repeats]) if (x.confidence !== undefined && (st === 'true' || st === 'false')) get(x.by).brier.push((x.confidence - (st === 'true' ? 1 : 0)) ** 2);
    for (const x of c.repeats) { const q = get(x.by); q.repeats++; seen(q, x.at); }
    for (const e of c.evidence) { const q = get(e.by); seen(q, e.at); if (!kinds[e.kind].external) q.opinions++; else { q.evidence++; if (e.checked) e.checked.ok ? q.confirmed++ : q.rejected++; } }
  }
  return [...m.values()].map(r => ({ ...r, calibration: r.brier.length ? 1 - r.brier.reduce((a, b) => a + b) / r.brier.length : null })).sort((a, b) => b.claims + b.evidence - a.claims - a.evidence);
}
/** Who to ask next: a draw from each record, so a strong record is asked most and a new one still gets its chances. */
export const pickContributor = (rows, rnd) => { let best = null, top = -1; for (const r of rows) { const x = gamma(1 + r.right, rnd), y = gamma(1 + r.wrong + r.rejected, rnd), v = x / (x + y); if (v > top) { top = v; best = r; } } return best; };
