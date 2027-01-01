// The one kind of proof the harness can do alone: exact arithmetic, read from the claim's own words.
// The claim itself is what gets evaluated, so nobody can attach a true sum to an unrelated sentence.
const MAX_DIGITS = 4000;
export function parseFormal(text) {
  const src = String(text).trim().replace(/[.。]\s*$/, '').replace(/[×·]/g, '*').replace(/[−–]/g, '-').replace(/÷/g, '/').replace(/≠/g, '!=').replace(/≤/g, '<=').replace(/≥/g, '>=');
  const prime = src.match(/^([\d\s,+\-*/^()%]+?)\s+is\s+(not\s+)?(?:a\s+)?prime(?:\s+number)?$/i);
  if (prime && /\d/.test(prime[1])) return { prime: prime[1], negate: !!prime[2] };
  const m = src.match(/^([\d\s,+\-*/^()%]+?)\s*(!=|<=|>=|=|<|>|\bis\b|\bequals\b)\s*([\d\s,+\-*/^()%]+)$/i);
  if (!m || !/\d/.test(m[1]) || !/\d/.test(m[3])) return null;
  return { left: m[1], op: /is|equals/i.test(m[2]) ? '=' : m[2], right: m[3] };
}
const gcd = (a, b) => { a = a < 0n ? -a : a; b = b < 0n ? -b : b; while (b) [a, b] = [b, a % b]; return a; };
const frac = (n, d = 1n) => { if (d === 0n) throw Error('division by zero'); if (d < 0n) { n = -n; d = -d; } const g = gcd(n, d) || 1n; return [n / g, d / g]; };
function evaluate(src) {
  const t = src.replace(/(\d),(?=\d{3}\b)/g, '$1').match(/\d+|[+\-*/^()%]/g) || [];
  if (src.replace(/(\d),(?=\d{3}\b)/g, '$1').replace(/[\s\d+\-*/^()%]/g, '')) throw Error('unreadable');
  let i = 0;
  const atom = () => {
    const x = t[i++];
    if (x === '(') { const v = sum(); if (t[i++] !== ')') throw Error('bracket'); return v; }
    if (x === '-') { const v = pow(); return [-v[0], v[1]]; }
    if (!/^\d+$/.test(x || '') || x.length > MAX_DIGITS) throw Error('unreadable');
    return [BigInt(x), 1n];
  };
  const pow = () => {
    const b = atom(); if (t[i] !== '^') return b; i++;
    const e = pow(); if (e[1] !== 1n || e[0] < 0n || e[0] > 4096n || String(b[0]).length * Number(e[0]) > MAX_DIGITS * 4) throw Error('power too large');
    return [b[0] ** e[0], b[1] ** e[0]];
  };
  const mul = () => { let a = pow(); while (/^[*/%]$/.test(t[i] || '')) { const o = t[i++], b = pow(); a = o === '*' ? frac(a[0] * b[0], a[1] * b[1]) : o === '/' ? frac(a[0] * b[1], a[1] * b[0]) : (() => { if (a[1] !== 1n || b[1] !== 1n || !b[0]) throw Error('remainder'); return [a[0] % b[0], 1n]; })(); } return a; };
  const sum = () => { let a = mul(); while (/^[+-]$/.test(t[i] || '')) { const o = t[i++], b = mul(); a = frac(o === '+' ? a[0] * b[1] + b[0] * a[1] : a[0] * b[1] - b[0] * a[1], a[1] * b[1]); } return a; };
  const v = sum(); if (i !== t.length) throw Error('unreadable'); return v;
}
const isPrime = n => { if (n < 2n) return false; if (n > 10n ** 12n) throw Error('too large to check here'); for (let d = 2n; d * d <= n; d += d === 2n ? 1n : 2n) if (n % d === 0n) return false; return true; };
/** true or false when it can be worked out exactly, null when it can't. */
export function runFormal(text) {
  const p = parseFormal(text); if (!p) return null;
  try {
    if (p.prime !== undefined) { const v = evaluate(p.prime); return (v[1] === 1n && isPrime(v[0])) !== p.negate; }
    const a = evaluate(p.left), b = evaluate(p.right), d = a[0] * b[1] - b[0] * a[1];
    return { '=': d === 0n, '!=': d !== 0n, '<': d < 0n, '>': d > 0n, '<=': d <= 0n, '>=': d >= 0n }[p.op];
  } catch { return null; }
}
