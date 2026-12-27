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

  return { gridLayout, cellXY, cellAt, parseLookups, rateOf, scale, bright };
})();
