// Lets a second model put the hidden states into words, and checks it instead of trusting it.
// It gets measurements only. Its name for the next answer is compared with what the looped model really said.
const pct = p => Math.round(p * 100), r1 = x => Math.round(x * 10) / 10;
/** The facts of a run as a second model may see them: no model name, and the last loop's answer held back. */
export function measurements(run) {
  const n = run.steps.length, hide = n > 1;
  return run.steps.map((s, i) => {
    const o = { loop: s.loop, turnDegrees: r1(s.turn), moved: pct(s.move) };
    if (s.gain && i < n - 1) { const g = s.gain.map(x => ({ word: x.label, from: pct(x.from), to: pct(x.to) })); if (g.length) o.answersThatMoved = g; }
    if (!hide || i < n - 1) { o.wouldAnswer = s.top.slice(0, 3).map(t => ({ word: t.label, percent: pct(t.p) })); o.doubtBits = r1(s.entropy); }
    if (s.reads) o.readMost = s.reads.slice(0, 3).map(x => ({ item: x.label, percent: pct(x.p) }));
    return o;
  });
}
export function describePrompt(run) {
  const n = run.steps.length;
  return `You are looking at measurements taken inside a looped transformer: the same layers are applied again on each loop, and the hidden state was read out after every loop. Describe what the state seems to be doing.

What was asked: ${run.question}
Loops run: ${n}
Measurements (turnDegrees = how far the state's direction turned in that loop; moved = size of the change, as a percent of the state; doubtBits = spread of the possible answers, 0 means certain; readMost = which inputs that loop paid attention to; answersThatMoved = how likely each answer was before and after that loop, in percent):
${JSON.stringify(measurements(run))}
${n > 1 ? `\nThe answer after loop ${n} is held back. Say which single word you expect, going only by these measurements.` : ''}
Rules: use only these numbers. Do not claim the model feels, wants or knows anything. If the numbers don't show something, say so.
Reply with JSON only: {"loops":[{"loop":1,"text":"one or two short sentences"}],"overall":"one or two sentences","unsure":"what these numbers cannot show","expected":${n > 1 ? '"one word"' : 'null'}}`;
}
export function readJson(text) { const s = String(text).replace(/```(?:json)?/g, ''); const a = s.indexOf('{'), b = s.lastIndexOf('}'); if (a < 0 || b < a) throw Error('That reply has no JSON in it.'); return JSON.parse(s.slice(a, b + 1)); }
/** Every number in the description must be one that was measured. Anything else is pointed out. */
export function checkDescription(run, reply) {
  const known = []; (function walk(v) { if (typeof v === 'number') known.push(v); else if (v && typeof v === 'object') Object.values(v).forEach(walk); })(measurements(run)); known.push(run.steps.length, 100, 0);
  (String(run.question).match(/\d+/g) || []).forEach(x => known.push(+x));
  const loops = (Array.isArray(reply.loops) ? reply.loops : []).slice(0, 4).map(l => ({ loop: Number(l.loop), text: String(l.text || '').slice(0, 500) })).filter(l => l.text);
  const overall = String(reply.overall || '').slice(0, 600), unsure = String(reply.unsure || '').slice(0, 400);
  if (!loops.length && !overall) throw Error('That reply has no description in it.');
  const odd = [...new Set(([...loops.map(l => l.text), overall].join(' ').match(/\d+(?:\.\d+)?/g) || []).filter(x => !known.some(k => Math.abs(k - +x) <= (x.includes('.') ? 0.051 : 0.51))))];
  const last = run.steps.at(-1).top[0].label.trim().toLowerCase(), said = String(reply.expected ?? '').trim().toLowerCase();
  return { loops, overall, unsure, odd, expected: run.steps.length > 1 && said ? { said: String(reply.expected).slice(0, 40), was: run.steps.at(-1).top[0].label, hit: said === last } : null };
}
/** Plain wording from fixed rules. No model involved. */
export function plain(run) {
  const S = run.steps, out = S.map((s, i) => {
    const t = s.top[0], sure = s.entropy < 0.15 ? 'It is sure' : s.entropy < 0.8 ? 'It is fairly sure' : s.entropy < 2.2 ? 'It is torn' : 'It has no clear answer', read = s.reads?.[0];
    return { loop: s.loop, text: `${read && read.p > 0.25 ? `Reads ${read.label} most (${pct(read.p)}%). ` : ''}${sure}: ${t.label.trim() || 'a blank'} at ${pct(t.p)}%${s.changed ? `, a change from ${S[i - 1].top[0].label.trim()}` : ''}. The state turns ${Math.round(s.turn)}°.` };
  });
  const settledAt = S.findIndex((s, i) => S.slice(i).every(x => x.top[0].label === S.at(-1).top[0].label)) + 1;
  return { loops: out, overall: S.length < 2 ? 'One loop, so there is no change to follow.' : settledAt === 1 ? 'The first loop already gives the final answer. The later loops change the state but not the answer.' : `The answer settles at loop ${settledAt}.` };
}
export const askPrompt = (question, brief) => `Answer with facts that can be checked, for a store that keeps only what outside evidence proves.

Question: ${question}

${brief}

Reply with JSON only: {"claims":[{"claim":"one sentence that is either true or false","scope":"when or where it holds, or empty","confidence":0.0,"evidence":[{"stance":"supports","kind":"primary_record | measurement | experiment | independent_report","quote":"exact words from the source","url":"https://...","observedOn":"YYYY-MM-DD"}]}]}
Give one to five claims. Your own opinion, a policy or a moral view is not evidence. If you have no real source, leave evidence empty. Never invent a quote or an address.`;
