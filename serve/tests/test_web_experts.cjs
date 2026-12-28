"use strict";
/* The Experts page's pure functions: grid geometry (fit and scroll), the cell round trip, lookup parsing and the brightness scale. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const src = fs.readFileSync(path.join(__dirname, "../web/experts.js"), "utf8");
const ctx = {};
// the page loads the live module first; experts.js builds its redraw gate from it
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../web/experts-live.js"), "utf8"), ctx);
vm.runInNewContext(src, ctx);
const X = ctx.BTViews.experts;

// The grid fits a 40x256 model in a 1900x870 box with two rows per layer and no scroll.
{
  const lay = X.gridLayout(40, 256, 1900, 870);
  assert.equal(lay.r, 2);
  assert.equal(lay.cols, 128);
  assert.ok(lay.pitch > 10.9 && lay.pitch < 11.1, "pitch " + lay.pitch);
  assert.equal(lay.scroll, false);
  assert.ok(lay.height <= 870 + 1e-9, "height " + lay.height);
}

// 41x512 at the same size is too dense to fit: it scrolls with a readable pitch.
{
  const lay = X.gridLayout(41, 512, 1900, 870);
  assert.equal(lay.r, 3);
  assert.equal(lay.cols, 171);
  assert.equal(lay.scroll, true);
  assert.ok(lay.pitch >= 9 && lay.pitch < 11.2, "pitch " + lay.pitch);
}

// A phone box scrolls, and the pitch stays at least 9 pixels.
{
  const lay = X.gridLayout(40, 256, 390, 740);
  assert.equal(lay.r, 7);
  assert.equal(lay.cols, 37);
  assert.equal(lay.scroll, true);
  assert.ok(lay.pitch >= 9, "pitch " + lay.pitch);
}

// Degenerate input gives null.
assert.equal(X.gridLayout(0, 256, 1900, 870), null);
assert.equal(X.gridLayout(40, 256, 0, 870), null);

// Every cell's centre maps back to the same cell, for the 40x256 grid and for the two scroll grids.
function roundTrip(L, E, W, H) {
  const lay = X.gridLayout(L, E, W, H);
  let n = 0;
  for (let layer = 0; layer < L; layer++) {
    for (let e = 0; e < E; e++) {
      const p = X.cellXY(lay, E, layer, e);
      assert.ok(p, `cellXY(${layer}, ${e}) is null`);
      const c = X.cellAt(lay, L, E, p.x, p.y);
      assert.ok(c && c.layer === layer && c.e === e, `round trip ${layer},${e} gave ${JSON.stringify(c)}`);
      n++;
    }
  }
  return n;
}
const pairs = roundTrip(40, 256, 1900, 870) + roundTrip(41, 512, 1900, 870) + roundTrip(40, 256, 390, 740);
assert.equal(roundTrip(40, 256, 1900, 870), 40 * 256);

// Points in the gaps and outside the band are empty.
{
  const lay = X.gridLayout(40, 256, 1900, 870);
  assert.equal(X.cellAt(lay, 40, 256, -50, 10), null, "left of the grid");
  assert.equal(X.cellAt(lay, 40, 256, 950, -5), null, "above the grid");
  assert.equal(X.cellAt(lay, 40, 256, 950, 99999), null, "below the grid");
  assert.equal(X.cellXY(lay, 256, 0, 256), null, "past the last expert");
}

// Lookups: a comma list with n items; an empty item is 0; an empty string is all zeros.
{
  assert.deepEqual(Array.from(X.parseLookups("3,,5", 3)), [3, 0, 5]);
  assert.deepEqual(Array.from(X.parseLookups("", 4)), [0, 0, 0, 0]);
  assert.equal(X.parseLookups("3,5", 3), null, "too short");
  assert.equal(X.parseLookups("3,5,1,2", 3), null, "too long");
  assert.equal(X.parseLookups("3,x,1", 3), null, "not a number");
  assert.equal(X.parseLookups("3,-1,1", 3), null, "negative");
  assert.equal(X.parseLookups(null, 3), null, "missing");
}

// Rate and scale: span 0 gives 0; the scale is the 99th percentile of the non-zero rates.
{
  assert.equal(X.rateOf(10, 0), 0);
  assert.equal(X.rateOf(10, 2), 5);
  assert.equal(X.scale([0, 0]), 0);
  assert.equal(X.scale([]), 0);
  const rates = Array.from({ length: 100 }, (_, i) => i + 1);
  assert.equal(X.scale(rates), 99);
  assert.equal(X.scale([0, 4, 0, 2]), 4);
}

// Brightness: sqrt of the rate over the top, capped at 1; no top gives 0.
{
  assert.equal(X.bright(0, 10), 0);
  assert.equal(X.bright(5, 0), 0);
  assert.equal(X.bright(10, 10), 1);
  assert.equal(X.bright(40, 10), 1);
  assert.ok(Math.abs(X.bright(2.5, 10) - 0.5) < 1e-12);
}

console.log(`test_web_experts: ok (${pairs} round-trip pairs)`);
