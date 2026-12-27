// Console screenshots without live data. Phase 1 (record): every view in every language is opened on the first build (the
// recording source) and each /api/* response is stored once. Phase 2 (replay): each build is opened with the same views, and
// its /api/* requests are answered from the store with page.route, so every build sees identical data.
// Streams (/stream): the store keeps the first SSE event; replay sends that event and ends the response (route.fulfill cannot hold a partial body).
// Views: console, chat, config, Share card (BTShare.open with a fixed best session). Languages en, ar, zh. 1280x900, clock fixed, animations off.
// node basalt-web-console-pixels.mjs OUTDIR tag=port [tag=port ...]   (the first tag records; PNGs go to OUTDIR/<tag>-<lang>-<view>.png)
// Prints a JSON report on stdout: per screenshot the share-card check (#sh-dl), page errors, and unrecorded requests.
import fs from 'fs'; import {createRequire} from 'module';
const {chromium} = createRequire(import.meta.url)('playwright');
const [,, OUT, ...args] = process.argv; fs.mkdirSync(OUT, {recursive: true});
const builds = args.map(a => { const [tag, port] = a.split('='); return {tag, base: `http://127.0.0.1:${port}`}; });
const LANGS = ['en', 'ar', 'zh'], VIEWS = ['console', 'chat', 'config', 'share'];
const FIXED = new Date('2026-06-15T12:00:00Z');
const CSS = '*,*::before,*::after{transition:none!important;animation:none!important;caret-color:transparent!important}';
const best = {model: 'Mock', dec: 50, pre: 900, gpu: 'RTX 5060 Ti', cpu: 'x', build: '1'};
const nap = ms => new Promise(r => setTimeout(r, ms));
const store = new Map(), missing = new Set(), report = {record: {}, shots: {}};
const isStream = u => /\/stream(\?|$)/.test(u.pathname);
const keys = (u, m = 'GET') => [`${m} ${u.pathname}${u.search}`, `${m} ${u.pathname}`];

async function firstEvent(url) {          // the first SSE event of a stream, then the connection is closed
  const ac = new AbortController(), timer = setTimeout(() => ac.abort(), 5000);
  try {
    const r = await fetch(url, {signal: ac.signal}), reader = r.body.getReader(), dec = new TextDecoder(); let buf = '';
    while (!buf.includes('\n\n')) { const {value, done} = await reader.read(); if (done) break; buf += dec.decode(value, {stream: true}); }
    await reader.cancel().catch(() => {});
    const i = buf.indexOf('\n\n');
    return {status: r.status, headers: {'content-type': 'text/event-stream', 'cache-control': 'no-cache'}, body: Buffer.from(i >= 0 ? buf.slice(0, i + 2) : buf)};
  } finally { clearTimeout(timer); }
}
const OMIT = new Set(['content-encoding', 'content-length', 'transfer-encoding', 'connection']);
async function recordRoute(route, base) {
  const req = route.request(), u = new URL(req.url());
  if (isStream(u)) {
    const ev = await firstEvent(base + u.pathname + u.search); for (const k of keys(u, req.method())) store.set(k, ev);
    await route.fulfill({status: ev.status, headers: ev.headers, body: ev.body }); return;
  }
  const r = await route.fetch({method: req.method(), postData: req.postDataBuffer() ?? undefined}), body = await r.body(), hdr = Object.fromEntries(Object.entries(r.headers()).filter(([k]) => !OMIT.has(k)));
  const rec = {status: r.status(), headers: hdr, body};
  for (const k of keys(u, req.method())) store.set(k, rec);
  await route.fulfill({status: rec.status, headers: rec.headers, body});
}
async function replayRoute(route) {
  const u = new URL(route.request().url());
  const rec = keys(u, route.request().method()).map(k => store.get(k)).find(Boolean);
  if (!rec) { missing.add(route.request().method() + ' ' + u.pathname + u.search); await route.fulfill({status: 404, body: 'not recorded'}); return; }
  await route.fulfill({status: rec.status, headers: rec.headers, body: rec.body});
}

async function view(b, lang, v, mode, tag) {
  // reduced motion: the Share card's own animation loop stays still; Math.random is seeded (the terrain and the pose use it)
  const c = await b.newContext({locale: 'en-US', viewport: {width: 1280, height: 900}, reducedMotion: 'reduce'});
  await c.addInitScript(l => { localStorage.setItem('basalt-lang', l); let s = 12345; Math.random = () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }, lang);
  const origin = new URL(tag.base).origin;
  await c.route(u => u.pathname.startsWith('/api/'), route => (mode === 'record' ? recordRoute(route, tag.base) : replayRoute(route)));
  const p = await c.newPage(); await p.clock.setFixedTime(FIXED);
  const errs = []; p.on('pageerror', e => errs.push(e.message));
  await p.goto(tag.base + '/', {waitUntil: 'load'}); await p.addStyleTag({content: CSS}); await nap(1200);
  const info = {};
  if (v === 'chat') { await p.evaluate(() => BTChat.toggle()); await nap(800); }
  if (v === 'config') { await p.evaluate(() => BTConfig.open()); await nap(800); }
  if (v === 'share') {
    await p.evaluate(bs => BTShare.open(bs), best).catch(e => { info.openError = e.message.slice(0, 200); });
    info.shDl = await p.waitForSelector('#sh-dl', {state: 'attached', timeout: 5000}).then(() => true, () => false);
    for (let k = 0; k < 60 && info.shDl && !(await p.evaluate(() => document.querySelector('#sh-dl').href.startsWith('blob:'))); k++) await nap(50);
    info.blob = info.shDl ? await p.evaluate(() => document.querySelector('#sh-dl').href.startsWith('blob:')) : false;
    await nap(500);
  }
  await p.addStyleTag({content: CSS});
  if (mode === 'replay') await p.screenshot({path: `${OUT}/${tag.tag}-${lang}-${v}.png`, animations: 'disabled'});
  info.errors = errs; await c.close(); void origin;
  return info;
}

const b = await chromium.launch();
for (const lang of LANGS) for (const v of VIEWS) report.record[`${lang}-${v}`] = await view(b, lang, v, 'record', builds[0]);
for (const tag of builds) for (const lang of LANGS) for (const v of VIEWS) report.shots[`${tag.tag}-${lang}-${v}`] = await view(b, lang, v, 'replay', tag);
await b.close();
report.stored = store.size; report.storedKeys = [...store.keys()]; report.missing = [...missing];
console.log(JSON.stringify(report, null, 1)); process.exit(0);
