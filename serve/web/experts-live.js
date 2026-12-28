"use strict";
/* The Experts page's live feed, with no drawing: the XHOT pair decoder, the playback queue that spaces the steps out,
   the brightness scale and the event-stream reader. Clocks are passed in, so the tests run without a browser. */
(globalThis.BTViews ??= {}).expertsLive = (() => {
  const WINDOW_MS = 1000;   // the rate and the step interval look back this far
  const EPS = 1e-9;         // slack for float comparisons of times, in ms
  const FLOOR = 0.45;       // a picked expert is never dimmer than this
  const TOP_SMOOTH = 0.2;   // share of the gap to the new 99th percentile taken each note
  const KEEP = 512;         // recent non-zero counts the scale remembers
  const PAIR = /^([0-9]+)(?::([0-9]+))?$/;
  const UINT32_MAX = 4294967295;

  // ---- XHOT pairs: "<gap>" or "<gap>:<count>", comma separated, rising; the first gap counts from -1 ----
  function decodePairs(str, n) {
    if (typeof str !== "string" || typeof n !== "number" || !Number.isSafeInteger(n) || n < 1) return null;
    const parts = str.split(",");
    const idx = new Uint32Array(parts.length);
    const count = new Uint32Array(parts.length);
    let prev = -1;
    for (let k = 0; k < parts.length; k++) {
      const m = PAIR.exec(parts[k]);
      if (!m) return null;
      const gap = Number(m[1]);
      const c = m[2] === undefined ? 1 : Number(m[2]);
      if (!Number.isSafeInteger(gap) || gap < 1 || c < 1 || c > UINT32_MAX) return null;
      const i = prev + gap;
      if (i >= n) return null;
      idx[k] = i;
      count[k] = c;
      prev = i;
    }
    return { idx, count };
  }

  // ---- playback queue ----
  // A step plays at the later of (its arrival + delayMs) and (the previous play + the running mean interval), so the
  // plays are evenly spaced, never early, and a pause does not pull the next step forward. When the head has waited
  // longer than maxMs, the late steps play at once, so the queue never grows past maxMs.
  function createQueue(opts = {}) {
    const delayMs = opts.delayMs ?? 150;
    const maxMs = opts.maxMs ?? 300;
    let pend = [];            // { step, at }, oldest first
    let arrivals = [];        // arrival times inside the last WINDOW_MS, oldest first
    let lastT = null;         // time of the newest arrival
    let decN = 0;             // decayed count of arrivals (time constant WINDOW_MS)
    let decT = 0;             // decayed time between arrivals, same decay: decT / decN is the mean interval
    let gap = 0;              // running mean step interval, ms (0 until known)
    let nextSlot = -Infinity; // earliest time the next play may go

    function prune(now) {
      while (arrivals.length && arrivals[0] <= now - WINDOW_MS) arrivals.shift();
    }

    function push(step, now) {
      prune(now);
      if (lastT === null || now - lastT >= WINDOW_MS) {
        decN = 1; decT = 0;   // after a pause the old estimate is stale; keep the last gap until a new one forms
      } else {
        const dt = now - lastT;
        const f = Math.exp(-dt / WINDOW_MS);
        decN = decN * f + 1;
        decT = decT * f + dt;
        if (decT > 0) gap = decT / decN;
      }
      lastT = now;
      arrivals.push(now);
      pend.push({ step, at: now });
    }

    // The steps due in this frame, in order. frameMs only guards the slow case: when steps come slower than frames,
    // at most one plays a frame, unless it is late.
    function take(now, frameMs) {
      const out = [];
      const slow = gap > frameMs;
      while (pend.length) {
        const head = pend[0];
        const late = now - head.at > maxMs;
        const slot = Math.max(nextSlot, head.at + delayMs);
        if (!late) {
          if (slot > now + EPS) break;
          if (slow && out.length) break;
        }
        pend.shift();
        out.push(head.step);
        nextSlot = late ? now : slot + gap;
      }
      return out;
    }

    function clear() {
      pend = [];
      arrivals = [];
      lastT = null;
      decN = 0;
      decT = 0;
      gap = 0;
      nextSlot = -Infinity;
    }

    // Steps received in the last second. Zero once the stream has been quiet for a second.
    function rate(now) {
      if (lastT === null || now - lastT >= WINDOW_MS || !(gap > 0)) return 0;
      return WINDOW_MS / gap;
    }

    return { push, take, clear, rate };
  }

  // ---- brightness scale ----
  // The top is the 99th percentile of recent non-zero counts, smoothed, so one big count does not dim the rest.
  function createScale() {
    const ring = new Float64Array(KEEP);
    let n = 0;
    let pos = 0;
    let top = 0;

    function percentile99() {
      const sorted = ring.slice(0, n).sort();
      return sorted[Math.min(n - 1, Math.floor(0.99 * n))];
    }

    function note(counts) {
      let added = false;
      for (const c of counts) {
        if (typeof c !== "number" || !(c > 0)) continue;
        ring[pos] = c;
        pos = (pos + 1) % KEEP;
        if (n < KEEP) n++;
        added = true;
      }
      if (!added || n === 0) return;
      const target = percentile99();
      top = top > 0 ? top + (target - top) * TOP_SMOOTH : target;
    }

    // 0 for no pick; sqrt of the count over the top, capped at 1 and never under FLOOR; with no top yet, 1.
    function level(count) {
      if (!(count > 0)) return 0;
      if (!(top > 0)) return 1;
      return Math.max(FLOOR, Math.min(1, Math.sqrt(count / top)));
    }

    return { level, note };
  }

  // ---- event stream reader ----
  // Reads text/event-stream over fetch (EventSource cannot send the key). Lines are split as they arrive, so a frame
  // may end anywhere, inside an event or a UTF-8 character. Reports only; no retry.
  function parseHot(text, onHot) {
    const parts = text.split(" ");
    if (parts.length !== 3 || !/^[0-9]+$/.test(parts[0]) || !/^[0-9]+$/.test(parts[1])) return;
    const layers = Number(parts[0]);
    const experts = Number(parts[1]);
    if (layers < 1 || experts < 1) return;
    const pairs = decodePairs(parts[2], layers * experts);
    if (pairs && onHot) onHot({ layers, experts, idx: pairs.idx, count: pairs.count });
  }

  async function openStream({ url, key, onGrid, onHot, onState, signal } = {}) {
    const say = (kind, detail) => { if (onState) onState(kind, detail); };
    const aborted = () => !!(signal && signal.aborted);
    const headers = { Accept: "text/event-stream" };
    if (key) headers.Authorization = "Bearer " + key;

    let res;
    try {
      res = await fetch(url, { cache: "no-store", headers, signal });
    } catch (e) {
      if (!aborted()) say("error", String((e && e.message) || e));
      return;
    }
    if (res.status === 401) return say("401");
    if (res.status === 404) return say("404");
    if (res.status === 503) return say("503");
    if (!res.ok || !res.body) return say("error", "HTTP " + res.status);
    say("open");

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let ev = "";
    let data = [];

    const dispatch = () => {
      const name = ev || "message";
      const text = data.join("\n");
      const hasData = data.length > 0;
      ev = "";
      data = [];
      if (!hasData) return;
      if (name === "grid") {
        let body;
        try { body = JSON.parse(text); } catch (_) { return; }
        if (onGrid) onGrid(body);
      } else if (name === "hot") {
        parseHot(text, onHot);
      }
    };

    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let k;
        while ((k = buf.indexOf("\n")) >= 0) {
          let line = buf.slice(0, k);
          buf = buf.slice(k + 1);
          if (line.endsWith("\r")) line = line.slice(0, -1);
          if (line === "") { dispatch(); continue; }
          if (line[0] === ":") continue;
          const c = line.indexOf(":");
          const field = c < 0 ? line : line.slice(0, c);
          let val = c < 0 ? "" : line.slice(c + 1);
          if (val[0] === " ") val = val.slice(1);
          if (field === "event") ev = val;
          else if (field === "data") data.push(val);
        }
      }
    } catch (e) {
      if (!aborted()) say("error", String((e && e.message) || e));
      return;
    }
    if (aborted()) return;
    say("end");
  }

  // ---- the redraw gate: a deadline that moves by one interval per draw, so the rate holds without drift or a burst ----
  function createGate(fps) {
    const limited = Number.isFinite(fps) && fps > 0;
    const step = limited ? 1000 / fps : 0;
    let next = null;                       // the next deadline, in ms; null until the first call after a reset
    return {
      due(now) {
        if (!limited) return true;
        if (next === null) next = now;
        if (now < next - 1) return false;
        next = now - next > step ? Math.max(next + step, now) : next + step;
        return true;
      },
      reset() { next = null; },
    };
  }

  return { decodePairs, createQueue, createScale, createGate, openStream };
})();
