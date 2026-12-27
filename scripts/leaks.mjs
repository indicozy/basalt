// Console leak check: repeat an action in blocks, force GC after each block, watch heap, DOM nodes, listeners, blob URLs.
// node basalt-web-console-leaks.mjs PORT [name part, ...]
import {createRequire} from 'module';
const {chromium} = createRequire(import.meta.url)('playwright');
const base = `http://127.0.0.1:${process.argv[2]}`, BLOCKS = 6, nap = ms => new Promise(r=>setTimeout(r,ms));
const ask = () => fetch(base+'/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:[{role:'user',content:'hi '+Math.random()}],max_tokens:16})}).then(r=>r.text()).then(()=>1,()=>0);
const best = {model:'Mock',dec:50,pre:900,gpu:'RTX 5060 Ti',cpu:'x',build:'1'};
const S = {
  'live requests + logs': async p => { for (let i=0;i<40;i++) await ask(); await nap(300); },
  'requests view, live': async p => { for (let i=0;i<40;i++) await ask(); await nap(2200); },
  'console/requests view switch': async p => p.evaluate(async () => { for (let i=0;i<8;i++) { for (const u of ['/api-monitor','/']) { history.pushState(null,'',u); dispatchEvent(new PopStateEvent('popstate')); await new Promise(r=>setTimeout(r,25)); } } }),
  'panel tabs': async p => p.evaluate(async () => { for (let i=0;i<6;i++) for (const t of ['req','stats','slots','hw','logs']) { document.querySelector(`#tabs [data-t="${t}"]`)?.click(); await new Promise(r=>setTimeout(r,5)); } }),
  'language switch': async p => p.evaluate(async () => { for (let i=0;i<1;i++) for (const c of Object.keys(BTI18N.names)) { BTI18N.setLang(c); for (let k=0;k<100&&BTI18N.lang!==c;k++) await new Promise(r=>setTimeout(r,10)); } }),
  'chat open/close': async p => p.evaluate(async () => { for (let i=0;i<20;i++) { BTChat.toggle(); await new Promise(r=>setTimeout(r,40)); } }),
  'config open/close': async p => { for (let i=0;i<10;i++) { await p.evaluate(()=>{BTConfig.open()}); await nap(60); await p.keyboard.press('Escape'); await nap(40); } },
  'share card open/close': async p => p.evaluate(async best => { for (let i=0;i<3;i++) { await BTShare.open(best); for (let k=0;k<100&&!document.querySelector('#sh-dl').href.startsWith('blob:');k++) await new Promise(r=>setTimeout(r,50)); document.querySelector('#sh-close').click(); } }, best),
};
async function run(name) {
  const b = await chromium.launch(), c = await b.newContext({locale:'en-US',viewport:{width:1280,height:900}}), p = await c.newPage(); const errs = new Set(); p.on('pageerror',e=>errs.add(e.message));
  await p.addInitScript(() => { const m = window.__blobs = new Map(), a = URL.createObjectURL, r = URL.revokeObjectURL; URL.createObjectURL = x => { const u = a.call(URL,x); m.set(u,x.size||0); return u; }; URL.revokeObjectURL = u => { m.delete(u); return r.call(URL,u); }; });
  const d = await c.newCDPSession(p); await d.send('Performance.enable'); await d.send('HeapProfiler.enable');
  await p.goto(base + (name.startsWith('requests view') ? '/api-monitor' : '/')); await nap(800);
  if (name.startsWith('live')) await p.click('#tabs [data-t="logs"]');
  const rows = [];
  for (let i=0;i<=BLOCKS;i++) { await S[name](p); for (let k=0;k<3;k++) { await d.send('HeapProfiler.collectGarbage'); await nap(60); }
    const m = Object.fromEntries((await d.send('Performance.getMetrics')).metrics.map(x=>[x.name,x.value]));
    const bl = await p.evaluate(()=>[__blobs.size,[...__blobs.values()].reduce((a,x)=>a+x,0)]);
    rows.push({heap:+(m.JSHeapUsedSize/1048576).toFixed(2),nodes:m.Nodes,listeners:m.JSEventListeners,blobs:bl[0],blobMB:+(bl[1]/1048576).toFixed(2)}); }
  await b.close(); const f = k => rows.map(r=>r[k]).join(' ');
  return `${name}\n  heap MB  ${f('heap')}\n  nodes    ${f('nodes')}\n  listen   ${f('listeners')}\n  blobs    ${f('blobs')}  (${f('blobMB')} MB)${errs.size?'\n  ERRORS '+[...errs].join(' | '):''}`;
}
console.log('first request ok:', await ask());
console.log((await Promise.all(Object.keys(S).filter(n=>process.argv.length<4||process.argv.slice(3).some(x=>n.includes(x))).map(n=>run(n).catch(e=>n+'\n  FAILED '+e.message.slice(0,300))))).join('\n')); process.exit(0);
