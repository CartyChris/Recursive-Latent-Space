// Draws the hidden states. Every dot is one token's state after one loop, placed by the three main directions of this run.
import { still } from './dom.js';
export const RAMP = ['#8f857f', '#ffe0d3', '#ffb598', '#ff8158', '#ff4a1c'];
export function stage(canvas) {
  const c = canvas.getContext('2d'); let run = null, yaw = .6, pitch = .35, prog = 0, auto = !still(), raf = 0, drag = null, last = 0;
  const proj = (p, W, H) => { const a = p[0] * Math.cos(yaw) - p[2] * Math.sin(yaw), b = p[0] * Math.sin(yaw) + p[2] * Math.cos(yaw), y = p[1] * Math.cos(pitch) - b * Math.sin(pitch), z = p[1] * Math.sin(pitch) + b * Math.cos(pitch), s = 1 / (1 + z * .28); return [W / 2 + a * s * W * .4, H / 2 - y * s * H * .41, s]; };
  const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  function draw() {
    const r = canvas.getBoundingClientRect(), d = Math.min(3, devicePixelRatio || 1), W = r.width, H = r.height; if (!W) return;
    if (canvas.width !== Math.round(W * d) || canvas.height !== Math.round(H * d)) { canvas.width = Math.round(W * d); canvas.height = Math.round(H * d); }
    c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, W, H); if (!run) return;
    const P = run.points, K = P.length - 1, T = P[0].length, f = T - 1, k = Math.min(K, prog), ki = Math.floor(k), fr = k - ki;
    c.lineCap = 'round';
    for (let t = 0; t < T; t++) {
      const me = t === f; if (me) continue;
      for (let i = 0; i < K; i++) { if (i >= k) break; const a = proj(P[i][t], W, H), e = Math.min(1, k - i), b = proj(mix(P[i][t], P[i + 1][t], e), W, H); c.globalAlpha = .3; c.strokeStyle = RAMP[i + 1]; c.lineWidth = 1; c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke(); }
      const q = proj(ki < K ? mix(P[ki][t], P[ki + 1][t], fr) : P[K][t], W, H); c.globalAlpha = .85; c.fillStyle = RAMP[0]; c.beginPath(); c.arc(q[0], q[1], 3 * q[2], 0, 7); c.fill();
    }
    // What the question read on the loop now showing: a line to each token, as strong as the attention.
    const s = run.steps[Math.min(K, Math.ceil(k)) - 1];
    if (s?.look) { const me = proj(ki < K ? mix(P[ki][f], P[ki + 1][f], fr) : P[K][f], W, H), lv = Math.max(0, Math.ceil(k) - 1); s.look.forEach((w, t) => { if (w < .06) return; const q = proj(ki < K ? mix(P[ki][t], P[ki + 1][t], fr) : P[lv + 1][t], W, H); c.globalAlpha = Math.min(1, w * 1.3); c.strokeStyle = '#fff'; c.lineWidth = 1 + w * 2; c.setLineDash([2, 5]); c.beginPath(); c.moveTo(me[0], me[1]); c.lineTo(q[0], q[1]); c.stroke(); c.setLineDash([]); if (w > .2) { c.globalAlpha = 1; c.fillStyle = '#fff'; c.font = '600 13px "Instrument Sans",sans-serif'; const w2 = c.measureText(run.tokens[t]).width; c.fillText(run.tokens[t], Math.max(6, Math.min(W - w2 - 6, q[0] + 8)), Math.max(16, q[1] - 8)); } }); }
    for (let i = 0; i < K; i++) { if (i >= k) break; const a = proj(P[i][f], W, H), e = Math.min(1, k - i), b = proj(mix(P[i][f], P[i + 1][f], e), W, H); c.globalAlpha = 1; c.strokeStyle = RAMP[i + 1]; c.lineWidth = 4; c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke(); }
    for (let i = 0; i <= K; i++) { if (i > k + .01) break; const q = proj(P[i][f], W, H); c.globalAlpha = 1; c.fillStyle = RAMP[i]; c.beginPath(); c.arc(q[0], q[1], 11, 0, 7); c.fill(); c.fillStyle = '#150f0c'; c.font = '700 13px "Instrument Sans",sans-serif'; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(i || '•', q[0], q[1] + .5); c.textAlign = 'left'; c.textBaseline = 'alphabetic'; }
    c.globalAlpha = 1;
  }
  function tick(ts) { if (!canvas.isConnected) { raf = 0; return; } const dt = Math.min(50, ts - (last || ts)); last = ts; if (run && prog < run.points.length - 1) prog = Math.min(run.points.length - 1, prog + dt / 850); if (auto && !drag) yaw += dt * .00016; draw(); raf = document.hidden || (!auto && prog >= (run?.points.length || 1) - 1 && !drag) ? 0 : requestAnimationFrame(tick); }
  const wake = () => { if (!raf) { last = 0; raf = requestAnimationFrame(tick); } };
  canvas.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; auto = false; canvas.setPointerCapture(e.pointerId); wake(); });
  canvas.addEventListener('pointermove', e => { if (!drag) return; yaw += (e.clientX - drag[0]) * .01; pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - drag[1]) * .01)); drag = [e.clientX, e.clientY]; });
  for (const n of ['pointerup', 'pointercancel']) canvas.addEventListener(n, () => { drag = null; });
  canvas.addEventListener('keydown', e => { const m = { ArrowLeft: [-.15, 0], ArrowRight: [.15, 0], ArrowUp: [0, .15], ArrowDown: [0, -.15] }[e.key]; if (m) { e.preventDefault(); auto = false; yaw += m[0]; pitch += m[1]; draw(); } });
  const ro = new ResizeObserver(() => draw()); ro.observe(canvas); document.addEventListener('visibilitychange', () => { if (!document.hidden && canvas.isConnected) wake(); });
  return { show(r, replay = true) { run = r; prog = replay && !still() ? 0 : r.points.length - 1; draw(); wake(); }, frame: () => prog };
}
