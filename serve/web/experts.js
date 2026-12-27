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

  // ---- the view: hexagons on one canvas, the caption in the footer, a tooltip; the shell calls start/stop ----
  const TIER_VARS = ["--t-vram", "--t-peer", "--t-cpu", "--t-bus"];
  const TIER_KEYS = ["expertsView.vram", "expertsView.peer", "expertsView.ram", "expertsView.file"];
  const LEVELS = 16;                       // brightness steps for lit cells
  const RADIUS = 0.9 / Math.sqrt(3);       // hexagon circumradius per pitch: a gap of about a tenth between neighbours
  const POLL_MS = 1000;
  const MAX_PX = 12e6;                     // canvas pixels: the dpr is capped so width x height stays under this

  const T = (k, p) => BTI18N.t(k, p);
  const fmtRate = x => (x >= 10 ? String(Math.round(x)) : String(Math.round(x * 10) / 10));
  const tierOf = code => { const t = code - 48; return t >= 0 && t < 4 ? t : 0; };
  // the same test as app.js: every model is parked or unloaded (and none loading)
  const noModel = m => {
    const ms = m && m.models;
    return Array.isArray(ms) && ms.length > 0 && !ms.some(x => (x.status?.value === "loaded" && x.parked_mib == null) || x.status?.value === "loading");
  };

  let on = false, seq = 0, timer = 0, blocked = false, ro = null;
  let metrics = null;                      // the /metrics state from the shell's stream
  let grid = null;                         // the last /api/experts/grid answer
  let geo = null;                          // the grid on screen: { L, E, rates, tier, top, lay }
  let pinned = null;                       // a tapped cell (touch) keeps its tip up
  let at = null;                           // the last pointer position over the grid, in client pixels
  const el = {};

  function elements() {
    el.main = document.getElementById("view-experts");
    el.wrap = document.getElementById("xp-wrap");
    el.cv = document.getElementById("xp-cv");
    el.tip = document.getElementById("xp-tip");
    el.cap = document.getElementById("xp-cap");
  }

  // a grid from the endpoint, read into per-cell rates and tiers; a malformed one gives null (the page shows idle)
  function build(g) {
    const L = g.layers, E = g.experts, n = L * E;
    const lookups = parseLookups(g.lookups, n);
    if (!(L >= 1 && E >= 1) || !lookups || typeof g.tier !== "string" || g.tier.length !== n) return null;
    const rates = new Float32Array(n);
    for (let i = 0; i < n; i++) rates[i] = rateOf(lookups[i], g.span_s);
    return { L, E, rates, tier: g.tier, top: scale(rates) };
  }

  // one state at a time, in this order: no model, a dense model, an engine without single experts, then the grid
  function render() {
    if (!el.cv) return;
    const none = noModel(metrics);
    const dense = !!(metrics && metrics.experts_map && metrics.experts_map.kind === "weights");
    const old = !!grid && grid.supported === false;
    const b = grid && grid.grid && !old ? build(grid.grid) : null;
    let cap = "";
    if (none) cap = T("expertsView.noModel");
    else if (dense) cap = T("expertsView.dense");
    else if (old) cap = T("expertsView.oldEngine");
    else if (b && b.top > 0) cap = T("expertsView.caption", { layers: b.L, experts: b.E, top: fmtRate(b.top) });
    else if (grid) cap = T("expertsView.idle");
    geo = !none && !dense && !old ? b : null;
    paint(geo);
    if (!geo) hideTip();
    else if (at && !el.tip.hidden) showTip(cellFor(at.x, at.y), at.x, at.y);   // a tip that is up follows the new data
    if (el.cap && el.cap.textContent !== cap) el.cap.textContent = cap;
  }

  // the canvas: one fill per bucket (four tiers at base alpha, 16 brightness levels); no loop, drawn on data and resize only
  function paint(b) {
    const cv = el.cv, W = el.wrap.clientWidth, H = el.wrap.clientHeight - 24;   // less the padding of .xp-wrap
    if (!b || !(W > 0) || !(H > 0)) { cv.width = 0; cv.height = 0; cv.style.width = ""; cv.style.height = ""; return; }
    const lay = gridLayout(b.L, b.E, W, H);
    if (!lay) return;
    b.lay = lay;
    const dpr = Math.max(1, Math.min(globalThis.devicePixelRatio || 1, 2, Math.sqrt(MAX_PX / (W * lay.height))));
    cv.style.width = W + "px";
    cv.style.height = lay.height + "px";
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(lay.height * dpr);
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, lay.height);
    const zero = [0, 1, 2, 3].map(() => new Path2D()), lit = Array.from({ length: LEVELS }, () => new Path2D());
    const R = lay.pitch * RADIUS;
    for (let layer = 0; layer < b.L; layer++) {
      for (let e = 0; e < b.E; e++) {
        const i = layer * b.E + e, c = cellXY(lay, b.E, layer, e);
        const br = bright(b.rates[i], b.top);
        hexPath(br > 0 ? lit[Math.min(LEVELS - 1, Math.floor(br * LEVELS))] : zero[tierOf(b.tier.charCodeAt(i))], c.x, c.y, R);
      }
    }
    const cs = getComputedStyle(document.documentElement);
    zero.forEach((p, t) => { g.globalAlpha = 0.2; g.fillStyle = cs.getPropertyValue(TIER_VARS[t]).trim() || "#888"; g.fill(p); });
    lit.forEach((p, k) => { g.globalAlpha = 1; g.fillStyle = BTConsoleKit.heatAt((k + 0.5) / LEVELS); g.fill(p); });
    g.globalAlpha = 1;
  }

  function hexPath(p, cx, cy, R) {
    for (let k = 0; k < 6; k++) {
      const a = (Math.PI / 180) * (60 * k - 90);       // pointy-top: a vertex straight up
      const x = cx + R * Math.cos(a), y = cy + R * Math.sin(a);
      if (k) p.lineTo(x, y); else p.moveTo(x, y);
    }
    p.closePath();
  }

  // ---- the tooltip: hit-tested by geometry, no DOM per cell ----
  function cellFor(clientX, clientY) {
    if (!geo || !geo.lay) return null;
    const r = el.cv.getBoundingClientRect();
    return cellAt(geo.lay, geo.L, geo.E, clientX - r.left, clientY - r.top);
  }
  function showTip(cell, clientX, clientY) {
    if (!cell || !geo) return hideTip();
    const i = cell.layer * geo.E + cell.e;
    const rate = geo.rates[i];
    el.tip.textContent = T("expertsView.tip", { layer: cell.layer, expert: cell.e, rate: fmtRate(rate), where: T(TIER_KEYS[tierOf(geo.tier.charCodeAt(i))]) });
    el.tip.hidden = false;
    const box = el.main.getBoundingClientRect(), tw = el.tip.offsetWidth, th = el.tip.offsetHeight;
    const x = clientX - box.left, y = clientY - box.top;
    let left = x + 14, top = y + 14;
    if (left + tw > box.width - 8) left = x - tw - 14;
    if (top + th > box.height - 8) top = y - th - 14;
    el.tip.style.left = Math.max(4, left) + "px";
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
  function onDoc(e) { if (pinned && !el.cv.contains(e.target)) { pinned = null; hideTip(); } }

  // ---- polling: one request a second while the view is on screen; a 401 waits for the key ----
  async function poll(my) {
    if (!on || my !== seq) return;
    if (document.hidden) return schedule(my);
    try {
      const key = BTLock.key();
      const r = await fetch("api/experts/grid", { cache: "no-store", headers: key ? { Authorization: "Bearer " + key } : {} });
      if (my !== seq) return;
      if (r.status === 401) { BTLock.show(!!key); blocked = true; return; }
      if (!r.ok) throw new Error("HTTP " + r.status);
      const body = await r.json();
      if (my !== seq) return;
      BTLock.hide();
      grid = body;
      render();
    } catch (_) { /* keep the picture on screen; the next poll tries again */ }
    schedule(my);
  }
  function schedule(my) {
    clearTimeout(timer);
    timer = 0;
    if (on && !blocked && my === seq) timer = setTimeout(() => poll(my), POLL_MS);
  }

  function start() {
    elements();
    on = true; blocked = false;
    el.cv.addEventListener("pointermove", onMove);
    el.cv.addEventListener("pointerleave", onLeave);
    el.cv.addEventListener("pointerdown", onDown);
    el.wrap.addEventListener("scroll", hideTip, { passive: true });
    document.addEventListener("pointerdown", onDoc);
    ro = new ResizeObserver(() => render());
    ro.observe(el.wrap);
    render();
    poll(seq);
  }
  function stop() {
    on = false; ++seq;
    clearTimeout(timer); timer = 0;
    if (ro) { ro.disconnect(); ro = null; }
    if (el.cv) {
      el.cv.removeEventListener("pointermove", onMove);
      el.cv.removeEventListener("pointerleave", onLeave);
      el.cv.removeEventListener("pointerdown", onDown);
      el.wrap.removeEventListener("scroll", hideTip);
    }
    document.removeEventListener("pointerdown", onDoc);
    pinned = null; at = null;
    hideTip();
  }
  function unlocked() { if (on) { blocked = false; poll(seq); } }
  function state(data) { metrics = data; render(); }

  return { gridLayout, cellXY, cellAt, parseLookups, rateOf, scale, bright, build, start, stop, unlocked, state };
})();
