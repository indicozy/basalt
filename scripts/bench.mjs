// Console load test through a proxy that behaves like a real link: every new TCP connection costs one round trip,
// data takes half a round trip each way, and all connections share one downlink.
// node basalt-web-console-bench.mjs before=18080 after=18081   -> JSON on stdout
import net from 'net'; import {createRequire} from 'module';
const {chromium} = createRequire(import.meta.url)('playwright');
const LINKS = [{name:'localhost'},{name:'10 Mbps, 60 ms',rtt:60,mbps:10}], RUNS = 7;
const med = a => [...a].sort((x,y)=>x-y)[a.length>>1];
function proxy(port, rtt, mbps) {
  const st = {conns:0,bytes:0}; let free = 0; const all = new Set();
  const s = net.createServer({allowHalfOpen:true}, c => {
    st.conns++; const u = net.connect({port,host:'127.0.0.1',allowHalfOpen:true}); all.add(c).add(u);
    for (const x of [c,u]) { x.setNoDelay(true); x.on('error',()=>{c.destroy();u.destroy()}); x.on('close',()=>all.delete(x)); }
    const open = performance.now() + rtt;               // the handshake
    const send = (dst, at, f) => setTimeout(() => { if (!dst.destroyed) f(); }, Math.max(0, at - performance.now()));
    let up = 0, down = 0;
    c.on('data', d => { up = Math.max(up, open, performance.now()) + 0; send(u, up + rtt/2, () => u.write(d)); });
    c.on('end', () => send(u, Math.max(up, open, performance.now()) + rtt/2 + 1, () => u.end()));
    u.on('data', d => { st.bytes += d.length;
      for (let i = 0; i < d.length; i += 16384) { const p = d.subarray(i, i+16384);
        free = Math.max(free, performance.now()) + p.length*8/(mbps*1000); down = free + rtt/2; send(c, down, () => c.write(p)); } });
    u.on('end', () => send(c, Math.max(down, performance.now() + rtt/2) + 1, () => c.end()));
  });
  return new Promise(r => s.listen(0,'127.0.0.1',()=>r({port:s.address().port,st,close(){for(const x of all)x.destroy();s.close()}})));
}
const b = await chromium.launch(), out = [];
for (const L of LINKS) {
  const vs = [];
  for (const arg of process.argv.slice(2)) { const [name,p] = arg.split('='); vs.push({name, px:await proxy(+p, L.rtt||0, L.mbps||1e6), first:[], repeat:[], errors:0}); }
  for (let i = 0; i < RUNS; i++) for (const v of i % 2 ? [...vs].reverse() : vs) {      // variants take turns, so background load hits all alike
    const c = await b.newContext({locale:'en-US'}), px = v.px;
    for (const w of ['first','repeat']) {
      const g = await c.newPage(); g.on('pageerror', e => { v.errors++; console.error(v.name, e.message); });
      const c0 = px.st.conns, b0 = px.st.bytes;
      await g.goto(`http://127.0.0.1:${px.port}/`, {waitUntil:'load'});
      const m = await g.evaluate(() => { const n = performance.getEntriesByType('navigation')[0], f = performance.getEntriesByType('resource').filter(e => /\/web\/|\/fonts\//.test(e.name) && e.transferSize > 0);
        return {ttfb:n.responseStart, ready:n.domContentLoadedEventEnd, load:n.loadEventEnd||n.loadEventStart, fcp:performance.getEntriesByName('first-contentful-paint')[0]?.startTime, files:f.length,
          fileTtfb:f.length ? f.map(e=>e.responseStart-e.fetchStart).sort((a,b)=>a-b)[f.length>>1] : 0}; });
      v[w].push({...m, conns:px.st.conns-c0, kb:(px.st.bytes-b0)/1024}); await g.close(); await new Promise(s=>setTimeout(s,100));
    }
    await c.close();
  }
  for (const v of vs) { for (const w of ['first','repeat']) out.push({link:L.name,name:v.name,visit:w,errors:v.errors,...Object.fromEntries(Object.keys(v[w][0]).map(k=>[k,Math.round(med(v[w].map(x=>x[k]??0))*10)/10]))}); v.px.close(); }
}
await b.close(); console.log(JSON.stringify(out)); console.error(out.map(o=>JSON.stringify(o)).join('\n')); process.exit(0);
