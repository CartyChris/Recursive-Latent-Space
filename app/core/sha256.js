// Small synchronous SHA-256, so the log's hash chain works the same in a browser and in Node.
const K = new Uint32Array(64), H0 = new Uint32Array(8);
{
  let n = 2, i = 0;
  const frac = x => ((x - Math.floor(x)) * 4294967296) >>> 0;
  while (i < 64) {
    let prime = true;
    for (let f = 2; f * f <= n; f++) if (n % f === 0) { prime = false; break; }
    if (prime) { if (i < 8) H0[i] = frac(Math.sqrt(n)); K[i++] = frac(Math.cbrt(n)); }
    n++;
  }
}
const rot = (x, n) => (x >>> n) | (x << (32 - n));
export function sha256(text) {
  const msg = new TextEncoder().encode(text);
  const buf = new Uint8Array(((msg.length + 72) >> 6) << 6);
  buf.set(msg); buf[msg.length] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(buf.length - 8, Math.floor(msg.length / 536870912));
  dv.setUint32(buf.length - 4, (msg.length << 3) >>> 0);
  const h = Uint32Array.from(H0), w = new Uint32Array(64);
  for (let o = 0; o < buf.length; o += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(o + i * 4);
    for (let i = 16; i < 64; i++) {
      const a = w[i - 15], b = w[i - 2];
      w[i] = w[i - 16] + (rot(a, 7) ^ rot(a, 18) ^ (a >>> 3)) + w[i - 7] + (rot(b, 17) ^ rot(b, 19) ^ (b >>> 10));
    }
    let [a, b, c, d, e, f, g, x] = h;
    for (let i = 0; i < 64; i++) {
      const t1 = (x + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0;
      const t2 = ((rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      x = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
    }
    [a, b, c, d, e, f, g, x].forEach((v, i) => { h[i] += v; });
  }
  return [...h].map(v => v.toString(16).padStart(8, '0')).join('');
}
// Key order must not change a hash, so objects are written with sorted keys.
export const canon = v => v === undefined ? 'null' : v === null || typeof v !== 'object' ? JSON.stringify(v)
  : Array.isArray(v) ? `[${v.map(canon).join(',')}]`
  : `{${Object.keys(v).filter(k => v[k] !== undefined).sort().map(k => JSON.stringify(k) + ':' + canon(v[k])).join(',')}}`;
