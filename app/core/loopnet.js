// Runs the small looped transformer for real, in plain JavaScript. The same block of layers is used again on every loop.
export const NAMES = ['Ann', 'Raj', 'Mia', 'Tom', 'Zoe', 'Ben', 'Kai', 'Liv', 'Sam', 'Eva', 'Leo', 'Ida'];

const half = h => { const s = h >> 15 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * 2 ** -14 * (m / 1024); };
export function loadNet(json) {
  const raw = atob(json.data), bytes = Uint8Array.from(raw, c => c.charCodeAt(0)), dv = new DataView(bytes.buffer), w = {}; let o = 0;
  for (const [name, shape] of json.tensors) { const n = shape.reduce((a, b) => a * b, 1), a = new Float32Array(n); for (let i = 0; i < n; i++, o += 2) a[i] = half(dv.getUint16(o, true)); w[name] = a; }
  return { ...json, data: undefined, w };
}
const norm = (x, T, D, g, b) => { const y = new Float32Array(T * D); for (let t = 0; t < T; t++) { let m = 0, v = 0; for (let i = 0; i < D; i++) m += x[t * D + i]; m /= D; for (let i = 0; i < D; i++) v += (x[t * D + i] - m) ** 2; const s = 1 / Math.sqrt(v / D + 1e-5); for (let i = 0; i < D; i++) y[t * D + i] = (x[t * D + i] - m) * s * g[i] + b[i]; } return y; };
const lin = (x, T, I, O, W, b) => { const y = new Float32Array(T * O); for (let t = 0; t < T; t++) for (let o = 0; o < O; o++) { let s = b ? b[o] : 0; const r = o * I, q = t * I; for (let i = 0; i < I; i++) s += W[r + i] * x[q + i]; y[t * O + o] = s; } return y; };
const soft = a => { let m = -Infinity, s = 0; for (const v of a) if (v > m) m = v; const y = Float32Array.from(a, v => Math.exp(v - m)); for (const v of y) s += v; return y.map(v => v / s); };

function layer(net, p, x, T) {
  const { w, d: D, heads: H } = net, hd = D / H, look = new Float32Array(T);
  const q3 = lin(norm(x, T, D, w[p + '.n1.weight'], w[p + '.n1.bias']), T, D, 3 * D, w[p + '.qkv.weight']), a = new Float32Array(T * D), sc = 1 / Math.sqrt(hd);
  for (let h = 0; h < H; h++) for (let t = 0; t < T; t++) {
    const s = new Float32Array(T); for (let u = 0; u < T; u++) { let v = 0; for (let i = 0; i < hd; i++) v += q3[t * 3 * D + h * hd + i] * q3[u * 3 * D + D + h * hd + i]; s[u] = v * sc; }
    const pr = soft(s); if (t === T - 1) for (let u = 0; u < T; u++) look[u] += pr[u] / H;
    for (let u = 0; u < T; u++) for (let i = 0; i < hd; i++) a[t * D + h * hd + i] += pr[u] * q3[u * 3 * D + 2 * D + h * hd + i];
  }
  const ao = lin(a, T, D, D, w[p + '.o.weight']); x = x.map((v, i) => v + ao[i]);
  const M = w[p + '.up.bias'].length, up = lin(norm(x, T, D, w[p + '.n2.weight'], w[p + '.n2.bias']), T, D, M, w[p + '.up.weight'], w[p + '.up.bias']).map(v => v > 0 ? v : 0);
  const dn = lin(up, T, M, D, w[p + '.down.weight'], w[p + '.down.bias']); return { x: x.map((v, i) => v + dn[i]), look };
}
export const entropy = p => { let s = 0; for (const v of p) if (v > 0) s -= v * Math.log2(v); return s; };

/** Runs up to `loops` loops. `stop(step)` may end it early: that is elastic depth. Nothing past the stop is computed. */
export function think(net, puzzle, { loops = 4, stop, graft } = {}) {
  const { w, d: D, n: N } = net, T = puzzle.cards.length + 1; let x = new Float32Array(T * D);
  puzzle.cards.forEach(([a, b], t) => { for (let i = 0; i < D; i++) x[t * D + i] = w['src.weight'][a * D + i] + w['dst.weight'][b * D + i]; });
  for (let i = 0; i < D; i++) x[(T - 1) * D + i] = w['start.weight'][puzzle.start * D + i] + w['hop.weight'][puzzle.hops * D + i];
  for (let l = 0; l < net.input; l++) x = layer(net, 'inp.' + l, x, T).x;
  const h0 = x, states = [x], steps = [];
  const read = s => soft(lin(norm(s.slice((T - 1) * D), 1, D, w['norm.weight'], w['norm.bias']), 1, D, N, w['head.weight']));
  // `graft` puts another run's state for the question in place of this one's after a loop: a test of what that state carries.
  const put = k => { if (graft && graft.after === k) { x = x.slice(); x.set(graft.state, (T - 1) * D); } };
  put(0);
  for (let k = 1; k <= loops; k++) {
    const prev = x; if (k > 1) x = x.map((v, i) => v + 0.5 * h0[i]); let look;
    for (let l = 0; l < net.inner; l++) ({ x, look } = layer(net, 'rec.' + l, x, T));
    states.push(x); const p = read(x), top = [...p].map((v, i) => [i, v]).sort((a, b) => b[1] - a[1]);
    let dot = 0, na = 0, nb = 0, mv = 0; for (let i = (T - 1) * D; i < T * D; i++) { dot += x[i] * prev[i]; na += x[i] ** 2; nb += prev[i] ** 2; mv += (x[i] - prev[i]) ** 2; }
    const step = { loop: k, probs: p, top: top.slice(0, 4).map(([id, v]) => ({ id, label: NAMES[id], p: v })), entropy: entropy(p), turn: Math.acos(Math.min(1, Math.max(-1, dot / Math.sqrt(na * nb)))) * 180 / Math.PI, move: Math.sqrt(mv / nb), look: [...look.slice(0, T - 1)], lookSelf: look[T - 1], changed: steps.length > 0 && steps.at(-1).top[0].id !== top[0][0] };
    steps.push(step); put(k); if (stop && k < loops && stop(step, steps)) break;
  }
  return { states, steps, tokens: T, dim: D, answer: steps.at(-1).top[0].id };
}

export function makeRng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const shuffle = (a, r) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
/** Twelve people pass a parcel around one circle. The right answer comes from following the cards, never from a model. */
export function makePuzzle(r, hops, n = 12, max = 6) {
  const ring = shuffle([...Array(n).keys()], r), next = Array(n); ring.forEach((p, i) => { next[p] = ring[(i + 1) % n]; });
  const cards = shuffle([...Array(n).keys()], r).map(i => [i, next[i]]), start = Math.floor(r() * n); hops ||= 1 + Math.floor(r() * max);
  return { cards, start, hops, ring, next };
}
export function follow(p) { const path = [p.start]; for (let i = 0; i < p.hops; i++) path.push(p.next[path.at(-1)]); return path; }
