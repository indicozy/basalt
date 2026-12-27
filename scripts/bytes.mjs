// Wire bytes of one console visit, per URL, counting everything received in load + WAIT ms (streams included). Per build: RUNS fresh contexts, each with a first visit and a repeat visit
// in the same context. Bytes are CDP Network.loadingFinished encodedDataLength (headers and body as sent on the wire).
// Console files = the page (/), /web/*, /fonts/*; everything else is "other".
// WAIT=ms after load (default 1500). LINK=10 adds a 10 Mbps, 60 ms link (CDP emulation). Status is the raw one (ExtraInfo), so a 304 shows as 304.
// node basalt-web-console-bytes.mjs before=18281 after=18282 > bytes.json
import {createRequire} from 'module';
const {chromium} = createRequire(import.meta.url)('playwright');
const RUNS = 5, med = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
const group = p => (p === '/' || p.startsWith('/web/') || p.startsWith('/fonts/')) ? 'console' : 'other';
const b = await chromium.launch(), out = {builds: {}};
const builds = process.argv.slice(2).map(a => a.split('='));
for (const [name, port] of builds) {
  const base = `http://127.0.0.1:${port}`, runs = {first: [], repeat: []};
  for (let i = 0; i < RUNS; i++) {
    const c = await b.newContext({locale: 'en-US', viewport: {width: 1280, height: 900}});
    const p = await c.newPage(), cdp = await c.newCDPSession(p);
    await cdp.send('Network.enable');
    const reqs = new Map(), done = new Map(), cached = new Set();
    cdp.on('Network.requestWillBeSent', e => reqs.set(e.requestId, e.request.url));
    cdp.on('Network.responseReceived', e => { const r = e.response; if (r.fromDiskCache || r.fromMemoryCache || r.fromServiceWorker) cached.add(e.requestId); reqs.set(e.requestId, r.url); done.set(e.requestId, r.status); });
    cdp.on('Network.requestServedFromCache', e => cached.add(e.requestId));
    const raw = new Map();
    cdp.on('Network.responseReceivedExtraInfo', e => raw.set(e.requestId, e.statusCode));
    if (process.env.LINK) await cdp.send('Network.emulateNetworkConditions', {offline: false, latency: 60, downloadThroughput: 10e6 / 8, uploadThroughput: 10e6 / 8});
    let bytes = new Map();
    // A stream (/api/state/stream, /api/logs/stream) never finishes inside the window, so its bytes come from dataReceived;
    // a finished response takes the total from loadingFinished (headers included).
    cdp.on('Network.dataReceived', e => bytes.set(e.requestId, (bytes.get(e.requestId) ?? 0) + e.encodedDataLength));
    cdp.on('Network.loadingFinished', e => bytes.set(e.requestId, e.encodedDataLength));
    for (const visit of ['first', 'repeat']) {
      reqs.clear(); done.clear(); cached.clear(); bytes = new Map();
      await p.goto(base + '/', {waitUntil: 'load'}); await new Promise(r => setTimeout(r, +(process.env.WAIT ?? 1500)));
      const list = [...new Set([...reqs.keys()])].filter(id => reqs.get(id)?.startsWith(base)).map(id => {
        const u = new URL(reqs.get(id)); return {path: u.pathname + (u.search ? '?…' : ''), group: group(u.pathname), status: raw.get(id) ?? done.get(id) ?? null,
          bytes: bytes.get(id) ?? 0, cache: cached.has(id)}; });
      runs[visit].push(list);
    }
    await c.close();
  }
  out.builds[name] = {port: +port, runs};
}
// Summary: per build and visit, medians over runs of console KB, other KB, and counts of full (200, not cached), cached, 304.
out.summary = {};
for (const [name, v] of Object.entries(out.builds)) {
  out.summary[name] = {};
  for (const visit of ['first', 'repeat']) {
    const rs = v.runs[visit], kb = g => med(rs.map(r => r.filter(x => x.group === g).reduce((s, x) => s + x.bytes, 0) / 1024));
    const cnt = f => med(rs.map(r => r.filter(f).length));
    out.summary[name][visit] = {consoleKB: +kb('console').toFixed(1), otherKB: +kb('other').toFixed(1),
      full: cnt(x => x.status === 200 && !x.cache), cached: cnt(x => x.cache), status304: cnt(x => x.status === 304), requests: cnt(() => true)};
  }
}
await b.close(); console.log(JSON.stringify(out, null, 1)); process.exit(0);
