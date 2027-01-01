// Tests and measurements on hidden states. Everything here is computed from real runs. Nothing is drawn from a story.
import { think } from './loopnet.js';
import { pca } from './geometry.js';
const row = (x, t, D) => x.subarray(t * D, (t + 1) * D), len = a => { let s = 0; for (const v of a) s += v * v; return Math.sqrt(s); };
const gapOf = (a, b) => { let d = 0, dot = 0; for (let i = 0; i < a.length; i++) { d += (a[i] - b[i]) ** 2; dot += a[i] * b[i]; } const A = len(a), B = len(b); return { gap: Math.sqrt(d) / ((A + B) / 2 || 1), angle: Math.acos(Math.min(1, Math.max(-1, dot / (A * B || 1)))) * 180 / Math.PI }; };

/** How far each token's state moved in each loop, and which answers each loop made likelier or less likely. */
export function changes(run, label) {
  run.steps.forEach((s, k) => {
    s.moves = Array.from({ length: run.tokens }, (_, t) => gapTo(row(run.states[k], t, run.dim), row(run.states[k + 1], t, run.dim)));
    const before = k ? run.steps[k - 1].probs : null; if (before) s.gain = [...s.probs].map((p, i) => ({ label: label(i), from: before[i], to: p })).filter(x => Math.abs(x.to - x.from) > .002).sort((a, b) => b.to - b.from - (a.to - a.from));
    if (s.gain?.length > 6) s.gain = [...s.gain.slice(0, 3), ...s.gain.slice(-3)];
  });
  return run;
}
const gapTo = (a, b) => { let d = 0; for (let i = 0; i < a.length; i++) d += (b[i] - a[i]) ** 2; return Math.sqrt(d) / (len(a) || 1); };

/** Two runs in one shared space: one scale, and the three directions in which the two questions' paths differ most. */
export function together(a, b) {
  const paths = [], rows = []; for (const r of [a, b]) for (const s of r.states) { paths.push(row(s, r.tokens - 1, r.dim)); for (let t = 0; t < r.tokens; t++) rows.push(row(s, t, r.dim)); }
  const { place, share } = pca(paths, a.dim), points = rows.map(place); let m = 0; for (const p of points) for (const v of p) m = Math.max(m, Math.abs(v)); let at = 0;
  const cut = r => r.states.map(() => Array.from({ length: r.tokens }, () => points[at++].map(v => v / (m || 1)))), n = Math.min(a.states.length, b.states.length);
  return { a: cut(a), b: cut(b), share, gap: Array.from({ length: n }, (_, k) => ({ loop: k, ...gapOf(row(a.states[k], a.tokens - 1, a.dim), row(b.states[k], b.tokens - 1, b.dim)) })) };
}
/** Puts run B's question state into run A after each loop, lets A go on, and sees whose answer comes out. */
export function swapTest(net, pa, a, pb, b) {
  const n = Math.min(a.steps.length, b.steps.length), D = a.dim, out = [];
  for (let k = 0; k < n; k++) { const r = think(net, pa, { loops: a.steps.length, graft: { after: k, state: row(b.states[k], b.tokens - 1, D) } }); out.push({ after: k, answer: r.answer, follows: r.answer === b.answer && a.answer !== b.answer ? 'b' : r.answer === a.answer ? 'a' : 'neither' }); }
  return out;
}
/** Takes each card away in turn and runs again. What the answer loses is how much it relied on that card. */
export function removeTest(net, puzzle, run) {
  return puzzle.cards.map((c, i) => { const r = think(net, { ...puzzle, cards: puzzle.cards.filter((_, j) => j !== i) }, { loops: run.steps.length }); return { card: i, from: run.steps.at(-1).probs[run.answer], to: r.steps.at(-1).probs[run.answer], answer: r.answer }; });
}
/** The same puzzle with one thing changed: who starts, how many passes, or where one person stands in the circle. */
export function variant(p, what, r = Math.random) {
  const n = p.ring.length, end = q => { let x = q.start; for (let i = 0; i < q.hops; i++) x = q.next[x]; return x; };
  for (let i = 0; i < 200; i++) {
    let q; if (what === 'start') q = { ...p, start: (p.start + 1 + Math.floor(r() * (n - 1))) % n };
    else if (what === 'hops') q = { ...p, hops: p.hops > 1 && (p.hops === 6 || r() < .5) ? p.hops - 1 : p.hops + 1 };
    else { const ring = [...p.ring], [x] = ring.splice(Math.floor(r() * n), 1); ring.splice(Math.floor(r() * n), 0, x); const next = Array(n); ring.forEach((a, j) => { next[a] = ring[(j + 1) % n]; }); q = { ...p, ring, next, cards: p.cards.map(([a]) => [a, next[a]]) }; }
    if (end(q) !== end(p)) return q;
  }
  return p;
}
