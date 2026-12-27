"use strict";
/* The Experts page's WebGL2 hexagons, the pure parts: the fire curve at fixed points, the pick rule (hotter, never above 1,
   never lower), the cooling cut, the epoch of the relative times, the dirty range, and the ember ramp against console-kit's
   heatAt. No GL here: the page test covers that. */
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

// the fire curve at fixed points: a pick from 0 to 1 at t0 = 0
const fire = (from, to, t, t0 = 0) => P.fireAt(from, to, t0, t);
assert.equal(P.RISE_MS, 50);
assert.equal(fire(0, 1, 0), 0, "the rise starts at from");
near(fire(0, 1, 25), 0.875, 1e-12, "ease-out at half the rise: 1 - 0.5^3");
assert.equal(fire(0, 1, 50), 1, "the rise ends at to");
near(fire(0, 1, 50 + 140), 0.55 * Math.exp(-1) + 0.45 * Math.exp(-140 / 800), 1e-12, "fast part at 140 ms");
near(fire(0, 1, 50 + 140), 0.5801, 1e-4, "about 0.58 one time constant after the rise");
near(fire(0, 1, 50 + 2000), 0.45 * Math.exp(-2000 / 800), 1e-6, "embers at 2 s: slow part only");
assert.ok(fire(0, 1, 50 + 2000) > P.CUT, "red embers still above the cut at 2 s");
assert.equal(fire(0, 1, 50 + 4000), 0, "zero under the cut");
assert.equal(fire(0.5, 0.5, 1e6), 0, "a cell long cold is zero");
// the rise is continuous at the cut: no jump at the end of the rise for a warm cell
near(fire(0.4, 0.9, 49.999), 0.9, 1e-3, "rise ends at to");
// from is kept at the start of a pick, not reset to zero
assert.equal(fire(0.4, 0.9, 0), 0.4, "a pick from heat 0.4 starts at 0.4");

// the pick rule: to = max(from, level) + 0.25 (1 - max) * level, at most 1
near(P.pickTo(0, 1), 1, 1e-12, "a full pick from cold");
near(P.pickTo(0, 0.5), 0.5 + 0.25 * 0.5 * 0.5, 1e-12, "a half pick from cold: a spark");
near(P.pickTo(0.9, 0.2), 0.9 + 0.25 * 0.1 * 0.2, 1e-12, "a small pick on a hot cell");
assert.equal(P.pickTo(1, 1), 1);
assert.ok(P.pickTo(0.3, 0.1) >= 0.3, "never below from");

// repeated picks get hotter, never above 1
for (const L of [0.05, 0.3, 0.7, 1]) {
  const s = P.store(1);
  let prevPeak = 0, t = 1000;
  for (let n = 0; n < 40; n++) {
    s.flash([0], [L], t);
    const peak = s.fl[1];                            // `to`: the peak of this pick (float32 store)
    assert.ok(peak <= 1 + 1e-6, `peak ${peak} above 1 at level ${L}`);
    assert.ok(peak >= prevPeak - 1e-6, `picks at ${L} made it cooler: ${peak} < ${prevPeak}`);
    prevPeak = peak;
    t += 100;
  }
  if (L === 1) assert.equal(prevPeak, 1, "a full level saturates at 1");
}

// a pick during cooling never lowers the heat, at any point of the cooling and any level
for (const L of [0.01, 0.1, 0.5, 1]) {
  for (const gap of [0, 20, 60, 150, 400, 900, 3000]) {
    const s = P.store(1);
    s.flash([0], [1], 0);
    const t = 50 + gap;                                   // the cooling after the rise, then a pick
    const f0 = s.fl[0], to0 = s.fl[1];                    // the first pick's curve, kept for comparison
    const before = P.fireAt(f0, to0, 0, t);
    s.flash([0], [L], t);
    assert.equal(s.fl[0], Math.fround(before), "from is the heat at the pick");
    // the new curve is never under the old one through the rise; later the tail restarts (a model property, not checked)
    for (let x = 0; x <= 50; x += 5) {
      const oldH = P.fireAt(f0, to0, 0, t + x), newH = P.fireAt(s.fl[0], s.fl[1], t, t + x);
      assert.ok(newH >= oldH - 1e-6, `pick at gap ${gap}, level ${L}, +${x} ms: ${newH} < ${oldH}`);
    }
  }
}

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

// active list and tick: a fire above the cut keeps draw true, cooled to zero lets go
{
  const s = P.store(10);
  s.flash([0, 3, 7], [1, 0.5, 0.2], 0);
  assert.equal(s.nAct, 3);
  assert.equal(s.tick(100), true);
  assert.equal(s.tick(4000), false);
  assert.equal(s.nAct, 0);
  // a pick on a cell already on: no duplicate in the list
  s.flash([4], [1], 5000); s.flash([4], [1], 5000);
  assert.equal(s.nAct, 1);
  // a cell that is still in its rise is not dropped, even when its heat starts at zero
  const r = P.store(2);
  r.flash([1], [0.01], 0);
  assert.equal(r.tick(10), true, "still rising");
}

// dirty range: the changed span since the last take, then nothing
{
  const s = P.store(100);
  s.flash([0], [0], 0); s.take();                  // a zero level is no pick; start clean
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
  near(s.fl[5], T0 - later, 1e-2, "relative time after rebase");
  // the shader's age (uNow - time) equals the exact one within float32 noise
  const age = (later - s.epoch) - s.fl[5];
  near(age, later - T0, 1e-2, "age");
  // a fresh pick after rebase is relative to the new epoch
  s.flash([0], [1], later + 7);
  assert.equal(s.fl[2], 7);
  near(s.fl[0], 0, 0, "from of a cold cell is 0");
}

// the time before the epoch (a clock step back) also rebases
{
  const s = P.store(1);
  s.flash([0], [1], 5000);
  s.flash([0], [1], 4000);
  assert.equal(s.epoch, 4000, "rebased on the earlier time");
}

// shader source: no random, no library, the constants written once, the line cap
const src = fs.readFileSync(path.join(webDir, "experts-gl.js"), "utf8");
assert.ok(!/Math\.random|crypto\.|require\(/.test(src), "no random, no require");
assert.ok(src.split("\n").length < 1000, "1000-line cap");
assert.ok(!/\bTAU\b|glowAt/.test(src), "the old fade is gone");

console.log("test_web_experts_gl: ok");
