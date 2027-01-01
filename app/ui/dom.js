export function h(tag, p, ...kids) {
  const ns = ['svg', 'path', 'line', 'text', 'circle', 'rect', 'g'].includes(tag), e = ns ? document.createElementNS('http://www.w3.org/2000/svg', tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(p || {})) { if (v === undefined || v === null || v === false) continue; if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else if (k === 'value' || k === 'checked' || k === 'disabled') e[k] = v; else e.setAttribute(k === 'cls' ? 'class' : k, v === true ? '' : v); }
  for (const k of kids.flat(9)) if (k !== null && k !== undefined && k !== false) e.append(k instanceof Node ? k : String(k));
  return e;
}
let t; export const toast = m => { const e = document.getElementById('toast'); e.textContent = m; clearTimeout(t); t = setTimeout(() => { e.textContent = ''; }, 5000); };
export const copy = async s => { try { await navigator.clipboard.writeText(s); toast('Copied.'); } catch { toast('Copying was blocked. Select the text and copy it by hand.'); } };
export const pct = p => p >= .995 && p < 1 ? '99%+' : Math.round(p * 100) + '%';
export const day = at => { const d = new Date(at); return isNaN(d) ? '' : d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }); };
export const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
