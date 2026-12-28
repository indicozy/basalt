"use strict";
/* The Experts page's pure functions: the hex grid geometry, the lookup parsing, the brightness scale. No DOM here, so the view and the tests share them. */
(globalThis.BTViews ??= {}).experts = (() => {
  const SQ = 0.866;     // row spacing of a pointy-top hex, in pitches
  const GAP = 0.25;     // space between two layer bands, in pitches
  const HALF = 0.577;   // centre to top or bottom edge (circumradius), in pitches
  const TAIL = 0.29;    // margin under the last row, in pitches
  const MAX_R = 16;

  const bandHeight = (L, r) => L * r * SQ + (L - 1) * GAP + TAIL;

  // Pick how many rows (r) a layer takes so the grid fits W x H, or scrolls when even the best fit is under minPitch.
  function gridLayout(L, E, W, H, minPitch = 9) {
    if (!(L >= 1 && E >= 1 && W > 0 && H > 0)) return null;
    let best = null;
    for (let r = 1; r <= MAX_R; r++) {
      const cols = Math.ceil(E / r);
      const pw = W / (cols + 0.5);
      const ph = H / bandHeight(L, r);
      const s = Math.min(pw, ph);
      if (!best || s > best.s) best = { r, cols, s };
    }
    if (best.s >= minPitch) {
      const pitch = best.s;
      return finish({ r: best.r, cols: best.cols, pitch, scroll: false }, L, W);
    }
    // Too small to read: the smallest r whose cells are wide enough, and let the page scroll down.
    for (let r = 1; r <= MAX_R; r++) {
      const cols = Math.ceil(E / r);
      const pw = W / (cols + 0.5);
      if (pw >= minPitch || r === MAX_R) return finish({ r, cols, pitch: pw, scroll: true }, L, W);
    }
    return null;
  }

  function finish(lay, L, W) {
    const width = lay.pitch * (lay.cols + 0.5);
    lay.x0 = Math.max(0, (W - width) / 2); // centre a grid that is narrower than the box
    lay.height = lay.pitch * bandHeight(L, lay.r);
    return lay;
  }

  // Centre of cell (layer, e) in CSS pixels. Null when the cell is outside the grid.
  function cellXY(lay, E, layer, e) {
    if (!lay || !(e >= 0 && e < E) || !(layer >= 0)) return null;
    const row = Math.floor(e / lay.cols), col = e % lay.cols;
    return {
      x: lay.x0 + lay.pitch * (col + 0.5 * (row & 1) + 0.5),
      y: lay.pitch * (layer * (lay.r * SQ + GAP) + row * SQ + HALF),
    };
  }

  // The cell under (x, y) in CSS pixels, or null in a gap, outside the band, or past the last expert.
  function cellAt(lay, L, E, x, y) {
    if (!lay || !(lay.pitch > 0)) return null;
    const xx = (x - lay.x0) / lay.pitch, yy = y / lay.pitch;
    const P = lay.r * SQ + GAP;
    const k = Math.floor(yy / P);
    let best = null;
    for (let layer = Math.max(0, k - 1); layer <= Math.min(L - 1, k + 1); layer++) {
      const local = yy - layer * P;
      const row0 = Math.round((local - HALF) / SQ);
      for (let row = Math.max(0, row0 - 1); row <= Math.min(lay.r - 1, row0 + 1); row++) {
        const col0 = Math.round(xx - 0.5 * (row & 1) - 0.5);
        for (let col = col0 - 1; col <= col0 + 1; col++) {
          if (col < 0 || col >= lay.cols) continue;
          const e = row * lay.cols + col;
          if (e >= E) continue;
          const d = Math.hypot(xx - (col + 0.5 * (row & 1) + 0.5), yy - (layer * P + row * SQ + HALF));
          if (!best || d < best.d) best = { d, layer, e };
        }
      }
    }
    return best && best.d <= 0.5 ? { layer: best.layer, e: best.e } : null;
  }

  // "a,,3" with n items; empty item = 0; an empty string = all zeros. Wrong length or a bad number gives null.
  function parseLookups(str, n) {
    if (!(n >= 0)) return null;
    if (str == null) return null;
    if (str === "") return new Float32Array(n);
    const items = String(str).split(",");
    if (items.length !== n) return null;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      if (items[i] === "") continue;
      const v = Number(items[i]);
      if (!Number.isFinite(v) || v < 0) return null;
      out[i] = v;
    }
    return out;
  }

  // Lookups per second over the window; a window of 0 seconds gives 0.
  function rateOf(lookups, spanS) {
    return spanS > 0 ? lookups / spanS : 0;
  }

  // The 99th percentile of the non-zero rates (nearest rank). None non-zero gives 0.
  function scale(rates) {
    const nz = [];
    for (const v of rates) if (v > 0) nz.push(v);
    if (!nz.length) return 0;
    nz.sort((a, b) => a - b);
    return nz[Math.min(nz.length - 1, Math.ceil(0.99 * nz.length) - 1)];
  }

  // Brightness 0..1 of a rate against the scale top; no top gives 0.
  function bright(rate, top) {
    if (!(top > 0) || !(rate > 0)) return 0;
    return Math.sqrt(Math.min(1, rate / top));
  }

  // ---- the view: the WebGL picture (experts-gl.js), fed by the live stream (experts-live.js); the shell calls start/stop ----
  const TIER_VARS = ["--t-vram", "--t-peer", "--t-cpu", "--warn"];
  const TIER_KEYS = ["expertsView.vram", "expertsView.peer", "expertsView.ram", "expertsView.file"];
  const CARD_COLS = ["#c2cad0", "#5f9fd8", "#9a86e0", "#6fb89a", "#c9a25a", "#c77f9b", "#7fb2b8", "#a3a86a"];   // base tint per GPU
  const LABELS_W = 56;                     // CSS pixels kept free on the left for the GPU labels
  const MAX_FPS = 60;                      // the most redraws a second; a higher refresh rate skips the extra ticks
  const GRID_URL = "api/experts/grid", LIVE_URL = "api/experts/live";
  const SECOND = 1000, BUSY_MS = 10000;    // the poll and reconnect pause; the pause when the server has no free place

  const T = (k, p) => BTI18N.t(k, p);
  const fmtRate = x => (x >= 10 ? String(Math.round(x)) : String(Math.round(x * 10) / 10));
  const tierOf = code => { const t = code - 48; return t >= 0 && t < 4 ? t : 0; };
  // the same test as app.js: every model is parked or unloaded (and none loading)
  const noModel = m => {
    const ms = m && m.models;
    return Array.isArray(ms) && ms.length > 0 && !ms.some(x => (x.status?.value === "loaded" && x.parked_mib == null) || x.status?.value === "loading");
  };

  let on = false, gen = 0, timer = 0, blocked = false, ro = null, abort = null;
  let gl = null, raf = 0, last = 0, capAt = 0;
  let queue = null, levels = null, waiting = 0;   // steps received and not yet played
  const gate = BTViews.expertsLive.createGate(MAX_FPS);   // decides which frame ticks draw
  let metrics = null;                      // the /metrics state from the shell's stream
  let grid = null;                         // the last grid answer
  let geo = null;                          // the grid on screen: { L, E, rates, tier, card, gpus, top }
  let lay = null, layKey = "", left = 0;   // its layout and the room kept for the labels
  let pinned = null;                       // a tapped cell (touch) keeps its tip up
  let at = null;                           // the last pointer position over the grid, in client pixels
  const el = {};

  function elements() {
    for (const [k, id] of [["main", "view-experts"], ["wrap", "xp-wrap"], ["stage", "xp-stage"], ["cv", "xp-cv"], ["gpus", "xp-gpus"], ["tip", "xp-tip"], ["cap", "xp-cap"]]) el[k] = document.getElementById(id);
  }

  // a grid from the server, read into per-cell rates, tiers and cards (-1: not on a card, or not told); a malformed one gives null
  function build(g) {
    const L = g.layers, E = g.experts, n = L * E;
    const lookups = parseLookups(g.lookups, n);
    if (!(L >= 1 && E >= 1) || !lookups || typeof g.tier !== "string" || g.tier.length !== n) return null;
    const rates = new Float32Array(n), tier = new Uint8Array(n), card = new Int8Array(n).fill(-1);
    const gpus = Array.isArray(g.gpus) ? g.gpus : [], cards = typeof g.cards === "string" && g.cards.length === n ? g.cards : null;
    for (let i = 0; i < n; i++) {
      rates[i] = rateOf(lookups[i], g.span_s);
      tier[i] = tierOf(g.tier.charCodeAt(i));
      const k = cards ? cards.charCodeAt(i) - 48 : -1;
      if (k >= 0 && k < gpus.length) card[i] = k;
    }
    return { L, E, rates, tier, card, gpus, top: scale(rates) };
  }

  // the runs of layers that sit whole on one card: [{ card, from, to }]
  function cardRuns(b) {
    const runs = [];
    for (let l = 0; l < b.L; l++) {
      const k = b.card[l * b.E];
      let whole = k >= 0;
      for (let e = 1; whole && e < b.E; e++) whole = b.card[l * b.E + e] === k;
      const r = runs[runs.length - 1];
      if (!whole) continue;
      if (r && r.card === k && r.to === l - 1) r.to = l; else runs.push({ card: k, from: l, to: l });
    }
    return runs;
  }

  // each card's share of the last second's lookups, 0..1
  function cardShares(b) {
    const sum = b.gpus.map(() => 0);
    let all = 0;
    for (let i = 0; i < b.rates.length; i++) { all += b.rates[i]; if (b.card[i] >= 0) sum[b.card[i]] += b.rates[i]; }
    return sum.map(s => (all > 0 ? s / all : 0));
  }

  function caption(now) {
    let cap = "";
    if (!gl) cap = T("expertsView.noWebgl");
    else if (noModel(metrics)) cap = T("expertsView.noModel");
    else if (metrics && metrics.experts_map && metrics.experts_map.kind === "weights") cap = T("expertsView.dense");
    else if (grid && grid.supported === false) cap = T("expertsView.oldEngine");
    else if (geo && geo.top > 0) {
      const parts = [T("expertsView.caption", { layers: geo.L, experts: geo.E, top: fmtRate(geo.top) })];
      const steps = Math.round(queue.rate(now));
      if (steps > 0) parts.push(T("expertsView.steps", { n: steps }));
      if (geo.gpus.length > 1) cardShares(geo).forEach((s, k) => parts.push(T("expertsView.cardShare", { n: geo.gpus[k].index, pct: Math.round(s * 100) })));
      cap = parts.join(" · ");
    } else if (grid) cap = T("expertsView.idle");
    if (el.cap && el.cap.textContent !== cap) el.cap.textContent = cap;
    capAt = now;
  }

  // the state after a grid, a resize or new metrics: no model, a dense model and an old engine show no grid
  function render() {
    if (!el.cv) return;
    const now = performance.now();
    const hide = !gl || noModel(metrics) || !!(metrics && metrics.experts_map && metrics.experts_map.kind === "weights") || (!!grid && grid.supported === false);
    const b = !hide && grid && grid.grid ? build(grid.grid) : null;
    if (b && geo && (b.L !== geo.L || b.E !== geo.E)) forget();
    geo = b;
    el.stage.hidden = !b;
    if (b) picture(b); else { hideTip(); layKey = ""; }
    if (b && at && !el.tip.hidden) showTip(cellFor(at.x, at.y), at.x, at.y);   // a tip that is up follows the new data
    caption(now);
    if (b) kick();
  }

  function picture(b) {
    const cs = getComputedStyle(el.wrap), W = el.wrap.clientWidth, H = el.wrap.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    if (!(W > 0) || !(H > 0)) return;
    const many = b.gpus.length > 1, room = many ? LABELS_W : 0, dpr = Math.max(1, Math.min(globalThis.devicePixelRatio || 1, 2));
    const key = [b.L, b.E, W, H, room, dpr].join();
    if (key !== layKey) {
      layKey = key;
      left = room;
      lay = gridLayout(b.L, b.E, W - room, H);
      const xy = new Float32Array(2 * b.L * b.E);
      for (let l = 0, i = 0; l < b.L; l++) for (let e = 0; e < b.E; e++) { const c = cellXY(lay, b.E, l, e); xy[i++] = c.x + left; xy[i++] = c.y; }
      gl.layout({ L: b.L, E: b.E, lay: xy, W, H: Math.min(H, Math.ceil(lay.height)), dpr, pitch: lay.pitch });
      el.stage.style.height = Math.ceil(lay.height) + "px";
    }
    const lv = new Float32Array(b.rates.length), card = new Uint8Array(b.rates.length);
    for (let i = 0; i < lv.length; i++) { lv[i] = bright(b.rates[i], b.top); card[i] = b.card[i] < 0 ? 15 : b.card[i]; }
    const root = getComputedStyle(document.documentElement);
    gl.base(lv, b.tier, card, { tier: TIER_VARS.map(v => root.getPropertyValue(v).trim() || "#888888"), card: many ? b.gpus.map((_, k) => CARD_COLS[k % CARD_COLS.length]) : [] });
    gl.scroll(el.wrap.scrollTop);
    labels(many ? cardRuns(b) : [], b);
  }

  function labels(runs, b) {
    const key = JSON.stringify([layKey, runs, b.gpus]);
    if (el.gpus.dataset.key === key) return;
    el.gpus.dataset.key = key;
    el.gpus.replaceChildren(...runs.map(r => {
      const d = document.createElement("div"), top = cellXY(lay, b.E, r.from, 0).y - lay.pitch * HALF, end = cellXY(lay, b.E, r.to, b.E - 1).y + lay.pitch * HALF;
      d.className = "xp-gpu";
      d.textContent = "GPU " + b.gpus[r.card].index;
      d.title = b.gpus[r.card].name || "";
      d.style.cssText = `top:${top}px;height:${end - top}px;left:${Math.max(0, lay.x0)}px;--c:${CARD_COLS[r.card % CARD_COLS.length]}`;
      return d;
    }));
  }

  // ---- the frame loop: plays the queued steps and lets the fires cool; it ends when nothing glows and nothing waits ----
  function kick() { if (on && gl && geo && !raf) { last = 0; gate.reset(); raf = requestAnimationFrame(frame); } }
  function frame(now) {
    raf = 0;
    if (!on || !gl || !geo) return;
    if (!gate.due(now)) { raf = requestAnimationFrame(frame); return; }
    const steps = queue.take(now, last ? now - last : 16);
    last = now;
    waiting = Math.max(0, waiting - steps.length);
    for (const s of steps) {
      if (s.layers !== geo.L || s.experts !== geo.E) continue;
      gl.flash(s.idx, Float32Array.from(s.count, levels.level), now);
    }
    const glows = gl.draw(now);
    if (now - capAt > SECOND) caption(now);
    if (glows || waiting > 0) raf = requestAnimationFrame(frame);
  }
  function forget() { waiting = 0; if (queue) queue.clear(); }

  // ---- the tooltip: hit-tested by geometry, no DOM per cell ----
  function cellFor(clientX, clientY) {
    if (!geo || !lay) return null;
    const r = el.stage.getBoundingClientRect();
    return cellAt(lay, geo.L, geo.E, clientX - r.left - left, clientY - r.top);
  }
  function showTip(cell, clientX, clientY) {
    if (!cell || !geo) return hideTip();
    const i = cell.layer * geo.E + cell.e, gpu = geo.card[i] >= 0 ? geo.gpus[geo.card[i]] : null;
    const where = gpu ? T("expertsView.tipGpu", { n: gpu.index }) : T(TIER_KEYS[geo.tier[i]]);
    el.tip.textContent = T("expertsView.tip", { layer: cell.layer, expert: cell.e, rate: fmtRate(geo.rates[i]), where });
    el.tip.hidden = false;
    const box = el.main.getBoundingClientRect(), tw = el.tip.offsetWidth, th = el.tip.offsetHeight;
    const x = clientX - box.left, y = clientY - box.top;
    let l = x + 14, top = y + 14;
    if (l + tw > box.width - 8) l = x - tw - 14;
    if (top + th > box.height - 8) top = y - th - 14;
    el.tip.style.left = Math.max(4, l) + "px";
    el.tip.style.top = Math.max(4, top) + "px";
  }
  function hideTip() { if (el.tip) el.tip.hidden = true; }

  function onMove(e) {
    if (e.pointerType === "touch" || pinned) return;
    at = { x: e.clientX, y: e.clientY };
    showTip(cellFor(at.x, at.y), at.x, at.y);
  }
  function onLeave() { if (!pinned) hideTip(); }
  function onDown(e) {
    if (e.pointerType !== "touch") return;
    at = { x: e.clientX, y: e.clientY };
    pinned = cellFor(at.x, at.y);          // a tap pins the tip; a tap on a gap or outside clears it
    if (pinned) showTip(pinned, at.x, at.y); else hideTip();
  }
  function onDoc(e) { if (pinned && !el.stage.contains(e.target)) { pinned = null; hideTip(); } }
  function onScroll() { hideTip(); if (gl && geo) { gl.scroll(el.wrap.scrollTop); kick(); } }
  function onVisible() { if (document.hidden) disconnect(); else connect(); }

  // ---- the data: the live stream; one grid a second instead with reduced motion or while the server has no free place ----
  const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  function disconnect() {
    ++gen;
    clearTimeout(timer); timer = 0;
    if (abort) { abort.abort(); abort = null; }
    forget();
  }
  function later(ms, fn) { const my = gen; clearTimeout(timer); timer = setTimeout(() => { if (on && my === gen) fn(); }, ms); }
  function gotGrid(body) { BTLock.hide(); grid = body; render(); }
  function locked() { blocked = true; BTLock.show(!!BTLock.key()); }

  function connect() {
    disconnect();
    if (!on || !gl || blocked || document.hidden) return;
    if (still()) return poll(Infinity);
    const my = gen, mine = f => (...a) => { if (on && my === gen) f(...a); };
    abort = new AbortController();
    BTViews.expertsLive.openStream({
      url: LIVE_URL, key: BTLock.key(), signal: abort.signal,
      onGrid: mine(gotGrid),
      onHot: mine(s => { levels.note(s.count); queue.push(s, performance.now()); waiting++; kick(); }),
      onState: mine(kind => {
        if (kind === "401") locked();
        else if (kind === "503") poll(performance.now() + BUSY_MS);
        else if (kind !== "open") later(SECOND, connect);
      }),
    });
  }

  // one grid a second until `until`, then the stream is tried again
  async function poll(until) {
    const my = gen;
    try {
      const key = BTLock.key();
      const r = await fetch(GRID_URL, { cache: "no-store", headers: key ? { Authorization: "Bearer " + key } : {} });
      if (!on || my !== gen) return;
      if (r.status === 401) return locked();
      if (!r.ok) throw new Error("HTTP " + r.status);
      const body = await r.json();
      if (!on || my !== gen) return;
      gotGrid(body);
    } catch (_) { if (!on || my !== gen) return; /* keep the picture on screen; the next poll tries again */ }
    later(SECOND, () => (performance.now() >= until ? connect() : poll(until)));
  }

  function start() {
    elements();
    on = true; blocked = false;
    queue ??= BTViews.expertsLive.createQueue();
    levels ??= BTViews.expertsLive.createScale();
    gl ??= BTViews.expertsGl.create(el.cv);
    layKey = "";
    el.stage.addEventListener("pointermove", onMove);
    el.stage.addEventListener("pointerleave", onLeave);
    el.stage.addEventListener("pointerdown", onDown);
    el.wrap.addEventListener("scroll", onScroll, { passive: true });
    document.addEventListener("pointerdown", onDoc);
    document.addEventListener("visibilitychange", onVisible);
    ro = new ResizeObserver(() => render());
    ro.observe(el.wrap);
    render();
    connect();
  }
  function stop() {
    on = false;
    disconnect();
    if (raf) { cancelAnimationFrame(raf); raf = 0; }
    if (ro) { ro.disconnect(); ro = null; }
    if (el.stage) {
      el.stage.removeEventListener("pointermove", onMove);
      el.stage.removeEventListener("pointerleave", onLeave);
      el.stage.removeEventListener("pointerdown", onDown);
      el.wrap.removeEventListener("scroll", onScroll);
    }
    document.removeEventListener("pointerdown", onDoc);
    document.removeEventListener("visibilitychange", onVisible);
    pinned = null; at = null;
    hideTip();
  }
  function unlocked() { if (on) { blocked = false; connect(); } }
  function state(data) { metrics = data; if (on) render(); }

  return { gridLayout, cellXY, cellAt, parseLookups, rateOf, scale, bright, build, cardRuns, cardShares, start, stop, unlocked, state };
})();
