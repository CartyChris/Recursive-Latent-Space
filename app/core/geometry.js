// Turns hidden states into something you can look at, without inventing anything.
/** The three directions in which these states differ most, found from the states themselves (power iteration). */
export function pca(rows, dim, k = 3) {
  const n = rows.length, mean = new Float64Array(dim); for (const r of rows) for (let i = 0; i < dim; i++) mean[i] += r[i] / n;
  const X = rows.map(r => Float64Array.from(r, (v, i) => v - mean[i])); let total = 0; for (const r of X) for (const v of r) total += v * v;
  const axes = [], share = [];
  for (let c = 0; c < k; c++) {
    let v = Float64Array.from({ length: dim }, (_, i) => Math.sin(i * 12.9898 + c * 78.233) + 0.01), lam = 0;
    for (let it = 0; it < 300; it++) {
      for (const a of axes) { let d = 0; for (let i = 0; i < dim; i++) d += a[i] * v[i]; for (let i = 0; i < dim; i++) v[i] -= d * a[i]; }
      const u = new Float64Array(dim); for (const r of X) { let s = 0; for (let i = 0; i < dim; i++) s += r[i] * v[i]; for (let i = 0; i < dim; i++) u[i] += s * r[i]; }
      const len = Math.hypot(...u) || 1e-12; let diff = 0; for (let i = 0; i < dim; i++) { const x = u[i] / len; diff += (x - v[i]) ** 2; v[i] = x; } lam = len; if (diff < 1e-14) break;
    }
    axes.push(v); share.push(total ? lam / total : 0);
  }
  const place = r => axes.map(a => { let s = 0; for (let i = 0; i < dim; i++) s += (r[i] - mean[i]) * a[i]; return s; });
  return { place, points: X.map(r => axes.map(a => { let s = 0; for (let i = 0; i < dim; i++) s += r[i] * a[i]; return s; })), share };
}
/** points[loop][token] = [x, y, z], scaled to fit a unit box. */
export function layout(run) {
  const rows = []; for (const s of run.states) for (let t = 0; t < run.tokens; t++) rows.push(s.subarray(t * run.dim, (t + 1) * run.dim));
  const { points, share } = pca(rows, run.dim); let m = 0; for (const p of points) for (const v of p) m = Math.max(m, Math.abs(v));
  return { points: run.states.map((_, k) => points.slice(k * run.tokens, (k + 1) * run.tokens).map(p => p.map(v => v / (m || 1)))), share };
}
