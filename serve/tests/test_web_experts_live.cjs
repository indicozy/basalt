"use strict";
/* The Experts page's live feed, no drawing: the XHOT pair decoder, the playback queue, the brightness scale and the
   event-stream reader. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const src = fs.readFileSync(path.join(__dirname, "../web/experts-live.js"), "utf8");
// The module runs in its own context, as the page does; fetch and TextDecoder come in through it.
const ctx = { TextDecoder, fetch: (...args) => globalThis.fetch(...args) };
vm.runInNewContext(src, ctx);
const L = ctx.BTViews.expertsLive;
const EPS = 1e-6;

const list = (a) => Array.from(a);

// Pair decoding: the three test strings from the spec, then the bad inputs.
{
  let p = L.decodePairs("2:5,2", 4);
  assert.deepEqual(list(p.idx), [1, 3]);
  assert.deepEqual(list(p.count), [5, 1]);
  p = L.decodePairs("1", 4);
  assert.deepEqual(list(p.idx), [0]);
  assert.deepEqual(list(p.count), [1]);
  p = L.decodePairs("4:3", 4);
  assert.deepEqual(list(p.idx), [3]);
  assert.deepEqual(list(p.count), [3]);
  assert.equal(L.decodePairs("0", 4), null, "gap under 1");
  assert.equal(L.decodePairs("1,0", 4), null, "gap under 1 after a pair");
  assert.equal(L.decodePairs("5", 4), null, "index past n");
  assert.equal(L.decodePairs("1:0", 4), null, "count under 1");
  assert.equal(L.decodePairs("x", 4), null, "not a number");
  assert.equal(L.decodePairs("1 2", 4), null, "space inside");
  assert.equal(L.decodePairs("1", "4"), null, "n not a number");
  assert.equal(L.decodePairs(12, 4), null, "pairs not a string");
}

// Queue helper: steps every stepMs from t=0, frames every frameMs; returns the play log.
function run(stepMs, frameMs, seconds, delayMs = 150) {
  const q = L.createQueue({ delayMs, maxMs: 300 });
  const plays = [];
  const frames = Math.round(seconds * 1000 / frameMs);
  let next = 0;
  let id = 0;
  const steps = Math.floor(seconds * 1000 / stepMs) + 1;
  for (let f = 0; f <= frames; f++) {
    const t = f * frameMs;
    while (next < steps && next * stepMs <= t + EPS) {
      q.push(id, next * stepMs);
      next++;
      id++;
    }
    const got = q.take(t, frameMs);
    plays.push({ t, got });
  }
  return { q, plays, pushed: id };
}

// Bursts of 5 every 50 ms play evenly: steady spacing is 10 ms and no 50 ms bucket is missed.
{
  const q = L.createQueue({ delayMs: 150, maxMs: 300 });
  const playTimes = [];
  let id = 0;
  for (let t = 0; t <= 3000 + EPS; t += 1) {
    if (Math.abs(t % 50) < EPS) for (let k = 0; k < 5; k++) q.push(id++, t);
    for (const _ of q.take(t, 1)) playTimes.push(t);
  }
  const steady = playTimes.filter((t) => t >= 1000 && t < 2500);
  const gaps = steady.slice(1).map((t, i) => t - steady[i]);
  assert.ok(gaps.length > 100, "steady plays");
  for (const g of gaps) assert.ok(Math.abs(g - 10) <= 1, `burst gap ${g} not 10 ms`);
  const rate = steady.length / 1.5;
  assert.ok(Math.abs(rate - 100) <= 1, `burst rate ${rate} not 100 a second`);
}

// 540 steps a second: 3 a frame at 180 Hz, 9 a frame at 60 Hz, once the rate has settled.
{
  for (const [hz, want] of [[180, 3], [60, 9]]) {
    const frameMs = 1000 / hz;
    const { plays } = run(1000 / 540, frameMs, 4);
    const settled = plays.filter((p) => p.t >= 1000 && p.t <= 3000);
    for (const p of settled) assert.equal(p.got.length, want, `at ${hz} Hz, frame at ${p.t.toFixed(1)} ms`);
  }
}

// 200 steps a second at 60 Hz: none lost, every step played 150 ms or more after it arrived, under 300 ms.
{
  const stepMs = 1000 / 200;
  const q = L.createQueue({ delayMs: 150, maxMs: 300 });
  const frameMs = 1000 / 60;
  const seconds = 10;
  let id = 0;
  let worst = 0;
  let best = Infinity;
  let played = 0;
  let steps = Math.floor(seconds * 1000 / stepMs) + 1;
  let next = 0;
  for (let f = 0; f * frameMs <= seconds * 1000 + 1000; f++) {
    const t = f * frameMs;
    while (next < steps && next * stepMs <= t + EPS) {
      q.push(next, next * stepMs);
      next++;
    }
    for (const id2 of q.take(t, frameMs)) {
      const delay = t - id2 * stepMs;
      worst = Math.max(worst, delay);
      best = Math.min(best, delay);
      played++;
    }
  }
  assert.equal(played, next, "no step lost");
  assert.ok(worst < 300, `worst delay ${worst.toFixed(1)} ms`);
  assert.ok(best >= 150 - EPS, `a step played early: ${best.toFixed(3)} ms`);
}

// An idle pause does not pull the next step forward.
{
  const q = L.createQueue({ delayMs: 150, maxMs: 300 });
  q.push("a", 0);
  assert.equal(JSON.stringify(q.take(150, 16)), JSON.stringify(["a"]));
  assert.equal(JSON.stringify(q.take(2000, 16)), JSON.stringify([]));
  q.push("b", 5000);
  assert.equal(JSON.stringify(q.take(5100, 16)), JSON.stringify([]), "b must not play before its delay");
  assert.equal(JSON.stringify(q.take(5150, 16)), JSON.stringify(["b"]));
  q.clear();
  assert.equal(q.rate(5150), 0);
}

// Rate: steps received in the last second.
{
  const q = L.createQueue();
  for (let i = 0; i < 540; i++) q.push(i, i * (1000 / 540));
  assert.ok(Math.abs(q.rate(999) - 540) <= 2, `rate ${q.rate(999)}`);
  assert.equal(q.rate(5000), 0);
}

// Brightness: 0 for no pick; never under 0.45 for a pick; capped at 1.
{
  const s = L.createScale();
  assert.equal(s.level(0), 0);
  s.note([1, 0, 2, 3, 100]);
  assert.equal(s.level(1), 0.45, "small pick floored");
  assert.ok(s.level(100) <= 1 && s.level(100) >= 0.45);
  assert.equal(s.level(10000), 1);
  for (let i = 0; i < 10; i++) s.note([50, 60]);
  assert.ok(s.level(1) >= 0.45);
}

// Stream: frames split at any byte, UTF-8 included, parse the same as one piece.
async function readAll(chunks, extra = {}) {
  const realFetch = globalThis.fetch;
  const log = [];
  const seen = [];
  globalThis.fetch = async (url, opts) => {
    seen.push({ url, auth: opts.headers.Authorization || null });
    const body = new ReadableStream({
      start(c) {
        for (const ch of chunks) c.enqueue(ch);
        c.close();
      },
    });
    return new Response(body, { status: 200 });
  };
  try {
    await L.openStream({
      url: "api/experts/live",
      key: extra.key,
      onGrid: (g) => log.push(["grid", g]),
      onHot: (h) => log.push(["hot", list(h.idx), list(h.count), h.layers, h.experts]),
      onState: (s, d) => log.push(["state", s, d ?? null]),
    });
  } finally {
    globalThis.fetch = realFetch;
  }
  return { log, seen };
}

const text = 'event: grid\ndata: {"name":"Zoë","v":1}\n\nevent: hot\ndata: 2 2 2:5,2\n\n' +
  'event: hot\ndata: 2 2 1\n\nevent: hot\r\ndata: 2 2 4:3\r\n\r\n: keepalive\n\n' +
  'event: hot\ndata: 2 2 5\n\n';
const bytes = new TextEncoder().encode(text);

(async () => {
  const whole = await readAll([bytes], { key: "k1" });
  assert.deepEqual(whole.seen, [{ url: "api/experts/live", auth: "Bearer k1" }]);
  const want = JSON.stringify(whole.log);
  assert.ok(whole.log.some((e) => e[0] === "grid" && e[1].name === "Zoë"));
  assert.equal(whole.log.filter((e) => e[0] === "hot").length, 3, "the bad pair string is dropped");
  assert.equal(whole.log[whole.log.length - 1][1], "end");

  for (let k = 1; k < bytes.length; k++) {
    const got = await readAll([bytes.slice(0, k), bytes.slice(k)], { key: "k1" });
    assert.equal(JSON.stringify(got.log), want, `split at byte ${k}`);
  }
  const bytewise = await readAll(Array.from(bytes, (b) => Uint8Array.of(b)));
  assert.equal(JSON.stringify(bytewise.log), JSON.stringify(whole.log.map((e) => e)), "byte by byte");

  for (const [status, name] of [[401, "401"], [404, "404"], [503, "503"]]) {
    const realFetch = globalThis.fetch;
    const log = [];
    globalThis.fetch = async () => new Response(null, { status });
    try {
      await L.openStream({ url: "x", onState: (s) => log.push(s) });
    } finally {
      globalThis.fetch = realFetch;
    }
    assert.deepEqual(log, [name]);
  }
// Redraw gate: ticks at a refresh rate, +-0.5 ms of deterministic jitter; the gate's draws are checked against 60 fps.
{
  const ticksOf = (hz, ms, from = 0) => {
    const out = [];
    for (let i = 0; ; i++) {
      const t = from + (i * 1000) / hz + 0.5 * Math.sin(i * 78.233);
      if (t >= from + ms) break;
      out.push(t);
    }
    return out;
  };
  const drawsOf = (fps, times) => {
    const gate = L.createGate(fps);
    return times.filter((t) => gate.due(t));
  };
  const step = 1000 / 60;
  for (const hz of [60, 144, 180]) {
    const ticks = ticksOf(hz, 2000);
    const draws = drawsOf(60, ticks);
    assert.ok(Math.abs(draws.length - 120) <= 120 * 0.03, `${hz} Hz: ${draws.length} draws in 2 s`);
    // never above 60 fps: the k-th draw is no earlier than (k-1) intervals after the first, less the 1 ms slack
    draws.forEach((t, k) => assert.ok((k * step) <= (t - draws[0]) + 1 + EPS, `${hz} Hz: draw ${k} too early`));
    if (hz === 60) assert.equal(draws.length, ticks.length, "60 Hz skipped a tick");
  }
  // a 5 s pause: no burst after it, and the draws resume on the rate
  for (const hz of [60, 144]) {
    const before = ticksOf(hz, 1000);
    const after = ticksOf(hz, 1000, 6000);
    const gate = L.createGate(60);
    const drawn = [...before, ...after].filter((t) => gate.due(t));
    // the rule catches up once: one extra draw at the resume, then the rate holds
    const first = drawn.filter((t) => t >= 6000 && t < 7000).length;
    const steady = drawn.filter((t) => t >= 6100 && t < 7000).length;
    assert.ok(first <= 62, `${hz} Hz after a pause: ${first} draws in 1 s`);
    assert.ok(steady <= 55, `${hz} Hz after a pause: ${steady} draws in the 0.9 s after the catch-up`);
    assert.ok(steady >= 52, `${hz} Hz after a pause: only ${steady} draws in the 0.9 s after the catch-up`);
  }
  // no limit: fps 0, negative, NaN and Infinity draw every tick
  const ticks = ticksOf(180, 500);
  for (const fps of [0, -5, NaN, Infinity]) {
    assert.equal(drawsOf(fps, ticks).length, ticks.length, `fps ${fps} limited`);
  }
  // reset: the first call after a reset is due again
  const g = L.createGate(60);
  assert.equal(g.due(100), true);
  assert.equal(g.due(101), false);
  g.reset();
  assert.equal(g.due(101), true);
}

console.log("test_web_experts_live: ok");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
