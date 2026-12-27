"use strict";
/* The Experts page's WebGL2 hexagons, the pure parts: the glow's decay and cut, the max rule of a flash, the epoch of the
   relative times, the dirty range, and the ember ramp against console-kit's heatAt. No GL here: the page test covers that. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webDir = path.join(__dirname, "../web");
const ctx = {};
vm.runInNewContext(fs.readFileSync(path.join(webDir, "experts-gl.js"), "utf8"), ctx);
const G = ctx.BTViews.expertsGl;
const P = G._pure;
const near = (a, b, eps, msg) => assert.ok(Math.abs(a - b) <= eps, `${msg}: ${a} vs ${b}`);

// no WebGL2, no canvas: null
assert.equal(G.create({ getContext: () => null }), null);
assert.equal(G.create(null), null);

// decay: exp(-dt / 180 ms), under 0.03 is zero
assert.equal(P.TAU, 180);
near(P.glowAt(1, 0, 180), Math.exp(-1), 1e-12, "one e-fold");
assert.equal(P.glowAt(1, 0, 0), 1);
assert.equal(P.glowAt(0.5, 0, 1000), 0, "faded under the cut is zero");
assert.ok(P.glowAt(1, 0, 600) > 0.03, "still above the cut at 600 ms");
assert.equal(P.glowAt(1, 0, 640), 0, "cut at ln(1/0.03) tau, about 631 ms");
assert.ok(P.glowAt(1, 0, 620) > 0.03, "still on just before it");

// the ember ramp is heatAt's, stop for stop
const ckSrc = fs.readFileSync(path.join(webDir, "console-kit.js"), "utf8");
const heatAt = vm.runInNewContext(ckSrc + "\n;BTConsoleKit.heatAt", {});
const parse = s => Array.from(s.match(/\d+/g), Number);
for (let k = 0; k <= 1000; k++) {
  const t = k / 1000;
  const want = parse(heatAt(t)), got = Array.from(P.heatRGB(t), Math.round);
  assert.deepEqual(got, want, `heat at ${t}`);
}
for (const s of P.STOPS) assert.deepEqual(Array.from(P.heatRGB(s[0]), Math.round), Array.from(s[1]), `stop ${s[0]}`);
assert.deepEqual(Array.from(P.heatRGB(-1), Math.round), Array.from(P.STOPS[0][1]), "clamped low");
assert.deepEqual(Array.from(P.heatRGB(2), Math.round), Array.from(P.STOPS[5][1]), "clamped high");

// colours: hex, short hex, rgb(), and 0..255 arrays
near(P.rgb("#ff8000")[1], 128 / 255, 1e-9, "hex");
near(P.rgb("#f80")[1], 136 / 255, 1e-9, "short hex");
near(P.rgb("rgb(255, 128, 0)")[1], 128 / 255, 1e-9, "rgb()");
near(P.rgb([255, 128, 0])[0], 1, 1e-9, "array");
assert.throws(() => P.rgb("oklch(0.7 0.1 200)"));

// max rule: a dimmer flash does not lower a glow still there; a brighter one does
{
  const s = P.store(4);
  s.flash([2], [0.8], 1000);
  s.flash([2], [0.3], 1100);                       // 0.8 * exp(-100/180) = 0.457 is still there
  assert.equal(s.fl[4], Math.fround(0.8), "dimmer flash kept the level");
  assert.equal(s.fl[5], 0, "and its time");
  s.flash([2], [0.9], 1100);                       // brighter: takes over
  assert.equal(Math.fround(s.fl[4]), Math.fround(0.9));
  assert.equal(s.fl[5], 100);
  // after the glow has gone, a dim flash does set the cell
  s.tick(1100 + 2000);
  assert.equal(s.nAct, 0, "the cell left the active list");
  s.flash([2], [0.1], 3200);
  assert.equal(Math.fround(s.fl[4]), Math.fround(0.1), "dim flash on a dark cell");
}

// active list and tick: a glow above the cut keeps draw true, below it lets go
{
  const s = P.store(10);
  s.flash([0, 3, 7], [1, 0.5, 0.2], 0);
  assert.equal(s.nAct, 3);
  assert.equal(s.tick(100), true);
  assert.equal(s.tick(180 * 10), false);
  assert.equal(s.nAct, 0);
  // flash a cell that is already on: no duplicate in the list
  s.flash([4], [1], 5000); s.flash([4], [1], 5000);
  assert.equal(s.nAct, 1);
}

// dirty range: the changed span since the last take, then nothing
{
  const s = P.store(100);
  s.flash([0], [0], 0); s.take();                  // the first epoch is a full upload; start clean
  s.flash([50, 9], [1, 1], 0);
  const d1 = s.take();
  assert.deepEqual([d1.lo, d1.hi, d1.full], [9, 50, false]);
  const d2 = s.take();
  assert.deepEqual([d2.lo, d2.hi, d2.full], [100, -1, false]);
}

// epoch: relative times stay exact at hours of uptime, and a rebase is flagged for the upload
{
  const s = P.store(2);
  const T0 = 3 * 3600e3 + 123.25;                  // three hours and a fraction
  s.flash([1], [1], T0);
  assert.equal(s.epoch, T0);
  s.take();
  const now = T0 + 20000;                          // inside the window: no rebase
  s.tick(now);
  assert.equal(s.take().full, false);
  const later = T0 + 50000;                        // past 30 s: rebased
  s.tick(later);
  const d = s.take();
  assert.equal(d.full, true);
  assert.equal(s.epoch, later);
  near(s.fl[3], T0 - later, 1e-2, "relative time after rebase");
  // the shader's age (uNow - time) equals the exact one within float32 noise
  const age = (later - s.epoch) - s.fl[3];
  near(age, later - T0, 1e-2, "age");
  // a fresh flash after rebase is relative to the new epoch
  s.flash([0], [1], later + 7);
  assert.equal(s.fl[1], 7);
  // the cell's glow, read through the store, equals glowAt
  near(P.glowAt(1, T0, later + 7), Math.exp(-(later + 7 - T0) / 180) < 0.03 ? 0 : Math.exp(-(later + 7 - T0) / 180), 1e-12, "glow");
}

// the time before the epoch (a clock step back) also rebases
{
  const s = P.store(1);
  s.flash([0], [1], 5000);
  s.flash([0], [1], 4000);
  assert.equal(s.epoch, 4000, "rebased on the earlier time");
}

// shader source: no random, and one module, no library
const src = fs.readFileSync(path.join(webDir, "experts-gl.js"), "utf8");
assert.ok(!/Math\.random|crypto\.|require\(/.test(src), "no random, no require");
assert.ok(src.split("\n").length < 1000, "1000-line cap");

console.log("test_web_experts_gl: ok");
