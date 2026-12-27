// Visible text of the console per language, with the clock fixed (page.clock), no chat requests, and at most 3 contexts at once.
// Phase A: each language as the stored choice, fresh load. Phase B: one page switched through every language; each
// switched-to text is compared with that language's fresh load (phase A). Digits are masked (times, counts, versions).
// Texts go to OUTDIR/<label>-<code>.txt for the cross-build diff.
// node basalt-web-console-text.mjs OUTDIR base=18281 new=18282 > text.json
import fs from 'fs'; import {createRequire} from 'module';
const {chromium} = createRequire(import.meta.url)('playwright');
const [,, OUT, ...builds] = process.argv; fs.mkdirSync(OUT, {recursive: true});
const nap = ms => new Promise(r => setTimeout(r, ms));
const mask = s => s.replace(/\d[\d:.,%\s]*\d|\d/g, '#');
const FIXED = new Date('2026-06-15T12:00:00Z'), LIMIT = 3;
const b = await chromium.launch();
async function pool(items, fn) { const out = []; let i = 0; await Promise.all(Array.from({length: LIMIT}, async () => { while (i < items.length) { const k = i++; out[k] = await fn(items[k]); } })); return out; }
const result = {};
for (const arg of builds) {
  const [label, port] = arg.split('='), base = `http://127.0.0.1:${port}`; result[label] = {port: +port};
  const probe = await b.newContext({locale: 'en-US', viewport: {width: 1280, height: 900}}); const pp = await probe.newPage();
  await pp.clock.setFixedTime(FIXED); await pp.goto(base + '/'); await nap(800);
  const langs = await pp.evaluate(() => Object.keys(BTI18N.names)); await probe.close();
  // Phase A
  const fresh = await pool(langs, async code => {
    const c = await b.newContext({locale: 'en-US', viewport: {width: 1280, height: 900}});
    await c.addInitScript(l => localStorage.setItem('basalt-lang', l), code);
    const p = await c.newPage(); await p.clock.setFixedTime(FIXED); const errs = [];
    p.on('pageerror', e => errs.push(e.message));
    await p.goto(base + '/'); await nap(1000);
    const lang = await p.evaluate(() => BTI18N.lang), text = mask(await p.evaluate(() => document.body.innerText));
    await c.close(); fs.writeFileSync(`${OUT}/${label}-${code}.txt`, text);
    return {code, lang, errors: errs, text};
  });
  result[label].fresh = Object.fromEntries(fresh.map(f => [f.code, {lang: f.lang, errors: f.errors, chars: f.text.length}]));
  // Phase B: switch through all languages on one page
  const sc = await b.newContext({locale: 'en-US', viewport: {width: 1280, height: 900}}); const sp = await sc.newPage();
  await sp.clock.setFixedTime(FIXED); const sErrs = []; sp.on('pageerror', e => sErrs.push(e.message));
  await sp.goto(base + '/'); await nap(800);
  const switched = {};
  for (const code of langs) {
    await sp.evaluate(c => BTI18N.setLang(c), code);
    let ok = false; for (let k = 0; k < 200; k++) { if (await sp.evaluate(c => BTI18N.lang === c, code)) { ok = true; break; } await nap(20); }
    await nap(500);
    const t = mask(await sp.evaluate(() => document.body.innerText));
    fs.writeFileSync(`${OUT}/${label}-switch-${code}.txt`, t);
    switched[code] = {reached: ok, matchesFresh: t === fresh.find(f => f.code === code).text};
  }
  await sc.close();
  result[label].switched = switched; result[label].switchErrors = sErrs;
  result[label].texts = Object.fromEntries(fresh.map(f => [f.code, f.text]));   // kept for the cross-build diff below
}
// Cross-build: base vs new, per language, fresh load and switched
const [A, B] = builds.map(x => x.split('=')[0]);
result.crossBuild = {};
for (const code of Object.keys(result[A].texts)) {
  const a = result[A].texts[code], c = result[B].texts[code];
  const la = a.split('\n'), lb = c.split('\n');
  const diff = [];
  for (let i = 0; i < Math.max(la.length, lb.length); i++) if (la[i] !== lb[i]) diff.push({line: i + 1, [A]: la[i] ?? null, [B]: lb[i] ?? null});
  result.crossBuild[code] = {equal: a === c, diffLines: diff.length, diff: diff.slice(0, 12)};
}
for (const l of [A, B]) delete result[l].texts;
await b.close(); console.log(JSON.stringify(result, null, 1)); process.exit(0);
