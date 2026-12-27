"use strict";
/* The Experts page's WebGL2 view: one instanced hexagon per expert cell on one viewport-sized canvas. Static centres
   (layout), a base tint and tier/card per cell (base, about once a second), and a fire per cell: `from`, `to` and the
   time of its last pick. The heat curve (fireAt) is written once in JS, for `from`, and once in the vertex shader, which
   computes the heat per cell. Pass 1 draws the bodies; pass 2 adds the soft glow of cells above GLOW_AT outside their
   edges. No library, no fallback: create() returns null without WebGL2. The pure parts (heat, pick rule, epoch, colour
   ramp) are exported as _pure for the node tests. */
(globalThis.BTViews ??= {}).expertsGl = (() => {
  // the fire curve, in ms and heat 0..1 (see research/basalt-expert-hex-live-spec.md, 3b)
  const RISE_MS = 50;                  // a pick climbs from `from` to `to` in this long, ease-out
  const FAST_MS = 140;                 // the white heat's cooling time constant
  const SLOW_MS = 800;                 // the red embers' cooling time constant
  const FAST_W = 0.55;                 // the share of the fast part; the slow part has the rest
  const PICK_GAIN = 0.25;              // a pick adds this share of the heat still missing, times its level
  const CUT = 0.03;                    // after the rise, under this a cell is zero
  const EMBER_AT = 0.3;                // from this heat up a cell shows the pure ember colour; below, it blends into its base
  const GLOW_AT = 0.8;                 // cells above this get a soft glow past their edge
  const GLOW_GAIN = 0.8;               // the glow's peak brightness
  const HALO_FRAC = 0.35;              // the glow's falloff length, of the hexagon's circumradius
  const GLOW_GEOM = 1.6;               // the glow quad's circumradius, of the hexagon's: it must reach the glow
  const REBASE_MS = 30000;             // relative times are kept against an epoch at most this old
  const RADIUS = 0.9 / Math.sqrt(3);   // circumradius per pitch, as experts.js: flat-to-flat gap is a tenth of the pitch
  const GEOM = 1.04;                   // the drawn hexagon is this much bigger; the edge is cut in the fragment shader
  // heatAt's ember stops (console-kit.js), the same table the shader interpolates
  const STOPS = [[0, [42, 51, 60]], [.30, [90, 42, 30]], [.48, [184, 64, 26]], [.64, [242, 102, 43]], [.82, [255, 181, 71]], [1, [255, 241, 214]]];
  const NEVER = -1e12;                 // a time long before any pick

  const clamp01 = v => v > 0 ? (v < 1 ? v : 1) : 0;   // NaN gives 0
  const clampInt = (v, a, b) => Math.min(b, Math.max(a, v | 0));
  const glsl = v => Number.isInteger(v) ? v + ".0" : String(v);   // a GLSL float literal

  // the heat of a pick: `from` at t0 (the heat then), `to` at the end of the rise, now (ms); the same as fire() in the shader
  function fireAt(from, to, t0, now) {
    const x = Math.max(0, now - t0);
    if (x < RISE_MS) {
      const e = x / RISE_MS;
      return from + (to - from) * (1 - (1 - e) ** 3);
    }
    const u = x - RISE_MS;
    const h = to * (FAST_W * Math.exp(-u / FAST_MS) + (1 - FAST_W) * Math.exp(-u / SLOW_MS));
    return h < CUT ? 0 : h;
  }

  // the `to` of a pick of `level` on a cell at heat `from`: never below from, never above 1
  function pickTo(from, level) {
    const m = Math.max(from, level);
    return Math.min(1, m + PICK_GAIN * (1 - m) * level);
  }

  // heatAt's arithmetic without the rounding: [r, g, b] in 0..255
  function heatRGB(t) {
    t = clamp01(t);
    const i = STOPS.findIndex(s => s[0] >= t), b = STOPS[Math.max(1, i)], a = STOPS[Math.max(0, i - 1)];
    const f = b[0] === a[0] ? 0 : (t - a[0]) / (b[0] - a[0]);
    return a[1].map((c, k) => c + (b[1][k] - c) * f);
  }

  // CPU state of the fires: from, to and the absolute time per cell; the three also kept relative to an epoch for the GPU
  function store(N) {
    const tAbs = new Float64Array(N).fill(NEVER);
    const fromH = new Float64Array(N), toH = new Float64Array(N);
    const fl = new Float32Array(3 * N);               // interleaved: from, to, time relative to the epoch (ms)
    for (let i = 0; i < N; i++) fl[3 * i + 2] = NEVER;
    const act = new Int32Array(N), pos = new Int32Array(N).fill(-1);   // cells not yet cooled to zero
    const s = { N, fl, epoch: NaN, nAct: 0, lo: N, hi: -1, full: false };

    function setEpoch(now) {
      const d = now - s.epoch;
      if (!(d >= 0 && d <= REBASE_MS)) {
        s.epoch = now;
        for (let i = 0; i < N; i++) fl[3 * i + 2] = tAbs[i] - now;
        s.full = true;
      }
    }

    // a pick: heats the cell from its heat now; a pick never lowers the heat
    s.flash = (idx, lv, now) => {
      setEpoch(now);
      for (let k = 0; k < idx.length; k++) {
        const i = idx[k], L = clamp01(lv[k]);
        if (!(L > 0) || !(i >= 0 && i < N)) continue;
        const from = fireAt(fromH[i], toH[i], tAbs[i], now), to = pickTo(from, L);
        fromH[i] = from; toH[i] = to; tAbs[i] = now;
        fl[3 * i] = from; fl[3 * i + 1] = to; fl[3 * i + 2] = now - s.epoch;
        if (pos[i] < 0) { pos[i] = s.nAct; act[s.nAct++] = i; }
        if (i < s.lo) s.lo = i;
        if (i > s.hi) s.hi = i;
      }
    };

    // drop the cells that have cooled to zero; true while any is left
    s.tick = now => {
      setEpoch(now);
      let k = 0;
      while (k < s.nAct) {
        const i = act[k];
        if (now - tAbs[i] >= RISE_MS && fireAt(fromH[i], toH[i], tAbs[i], now) === 0) {
          pos[i] = -1;
          s.nAct--;
          if (k < s.nAct) { act[k] = act[s.nAct]; pos[act[k]] = k; }
        } else k++;
      }
      return s.nAct > 0;
    };

    // the changed range since the last take: [lo, hi] inclusive, or everything after a rebase
    s.take = () => {
      const d = { lo: s.lo, hi: s.hi, full: s.full };
      s.lo = N; s.hi = -1; s.full = false;
      return d;
    };
    return s;
  }

  // a colour: [r, g, b] in 0..255, "#rgb", "#rrggbb" or "rgb(r, g, b)"; returns 0..1 components
  function rgb(c) {
    if (Array.isArray(c)) return c.slice(0, 3).map(v => v / 255);
    let m = /^#([0-9a-f]{6})$/i.exec(c);
    if (m) { const n = parseInt(m[1], 16); return [n >> 16 & 255, n >> 8 & 255, n & 255].map(v => v / 255); }
    m = /^#([0-9a-f]{3})$/i.exec(c);
    if (m) return [...m[1]].map(h => parseInt(h + h, 16) / 255);
    m = /rgba?\(\s*(\d+)\D+(\d+)\D+(\d+)/.exec(c);
    if (m) return [m[1], m[2], m[3]].map(v => +v / 255);
    throw new Error("experts-gl: colour not hex or rgb(): " + c);
  }

  const VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec2 aCentre;
layout(location = 2) in vec4 aInfo;
layout(location = 3) in vec3 aFire;
uniform vec2 uView;
uniform float uScroll;
uniform float uNow;
uniform float uRg;
uniform float uGlow;
uniform vec3 uTier[4];
uniform vec3 uCard[16];
uniform float uCardOn[16];
out vec2 vLocal;
out vec3 vBase;
out float vBaseA;
out float vHeat;
// the fire curve: f = from, to, time of the pick (ms since the epoch); the same as fireAt() in JS
float fire(vec3 f, float now) {
  float x = max(now - f.z, 0.0);
  if (x < ${glsl(RISE_MS)}) return f.x + (f.y - f.x) * (1.0 - pow(1.0 - x / ${glsl(RISE_MS)}, 3.0));
  float u = x - ${glsl(RISE_MS)};
  float h = f.y * (${glsl(FAST_W)} * exp(-u / ${glsl(FAST_MS)}) + ${glsl(1 - FAST_W)} * exp(-u / ${glsl(SLOW_MS)}));
  return h < ${glsl(CUT)} ? 0.0 : min(h, 1.0);
}
void main() {
  float h = fire(aFire, uNow);
  if (uGlow > 0.5 && h <= ${glsl(GLOW_AT)}) {                // no glow for this cell: a point off the screen
    gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
    vLocal = vec2(0.0); vBase = vec3(0.0); vBaseA = 0.0; vHeat = 0.0;
    return;
  }
  vec2 p = aCentre - vec2(0.0, uScroll) + aCorner * uRg;
  vLocal = aCorner * uRg;
  gl_Position = vec4(p.x / uView.x * 2.0 - 1.0, 1.0 - p.y / uView.y * 2.0, 0.0, 1.0);
  int tier = clamp(int(aInfo.y * 255.0 + 0.5), 0, 3);
  int card = clamp(int(aInfo.z * 255.0 + 0.5), 0, 15);
  vec3 c = uTier[tier];
  if (uCardOn[card] > 0.5) c = mix(c, uCard[card], 0.5);
  vBase = c;
  vBaseA = 0.2 + 0.15 * aInfo.x;
  vHeat = h;
}`;

  const FS = `#version 300 es
precision highp float;
in vec2 vLocal;
in vec3 vBase;
in float vBaseA;
in float vHeat;
uniform float uR;
uniform float uHalo;
uniform float uGlow;
uniform vec3 uStopCol[6];
uniform float uStopPos[6];
out vec4 o;
vec3 heat(float t) {
  if (t <= uStopPos[0]) return uStopCol[0];
  for (int k = 1; k < 6; k++) {
    if (t <= uStopPos[k]) return mix(uStopCol[k - 1], uStopCol[k], (t - uStopPos[k - 1]) / (uStopPos[k] - uStopPos[k - 1]));
  }
  return uStopCol[5];
}
void main() {
  vec2 q = abs(vLocal);
  float d = max(q.x, 0.5 * q.x + 0.8660254 * q.y) - 0.8660254 * uR;   // signed distance to a pointy-top hexagon
  if (uGlow > 0.5) {                                                  // pass 2: the glow, only outside the edge, added
    if (d <= 0.0) discard;
    float k = smoothstep(${glsl(GLOW_AT)}, 1.0, vHeat) * exp(-d / uHalo) * ${glsl(GLOW_GAIN)};
    o = vec4(heat(vHeat) * k, k);
    return;
  }
  float aa = max(fwidth(d), 1e-4);
  float cov = clamp(0.5 - d / aa, 0.0, 1.0);
  float w = clamp(vHeat / ${glsl(EMBER_AT)}, 0.0, 1.0);                // the last embers melt into the base, never under it
  o = mix(vec4(vBase * vBaseA, vBaseA), vec4(heat(vHeat), 1.0), w) * cov;
}`;

  function create(canvas) {
    const gl = canvas && typeof canvas.getContext === "function"
      ? canvas.getContext("webgl2", { antialias: false, alpha: true, premultipliedAlpha: true }) : null;
    if (!gl) return null;

    let R = null, view = null, st = null, info = null, lost = false, dead = false;
    const tierRGB = new Float32Array(12), cardRGB = new Float32Array(48), cardOn = new Float32Array(16);
    const stopCol = new Float32Array(18), stopPos = new Float32Array(6);
    STOPS.forEach((s, k) => { stopPos[k] = s[0]; stopCol.set(s[1].map(c => c / 255), 3 * k); });

    function shader(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error("experts-gl: " + gl.getShaderInfoLog(sh));
      return sh;
    }

    function program() {
      const p = gl.createProgram();
      gl.attachShader(p, shader(gl.VERTEX_SHADER, VS));
      gl.attachShader(p, shader(gl.FRAGMENT_SHADER, FS));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("experts-gl: " + gl.getProgramInfoLog(p));
      return p;
    }

    // every GPU object from scratch (first use, and after a lost context)
    function build() {
      const p = program();
      gl.useProgram(p);
      const U = {};
      for (const n of ["uView", "uScroll", "uNow", "uRg", "uGlow", "uTier", "uCard", "uCardOn", "uR", "uHalo", "uStopCol", "uStopPos"]) U[n] = gl.getUniformLocation(p, n);
      gl.uniform3fv(U.uStopCol, stopCol);
      gl.uniform1fv(U.uStopPos, stopPos);
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const corner = gl.createBuffer(), cv = [];
      gl.bindBuffer(gl.ARRAY_BUFFER, corner);
      for (let k = 0; k < 6; k++) {                      // six triangles from the centre, unit circumradius
        const a0 = (Math.PI / 180) * (-90 + 60 * k), a1 = a0 + Math.PI / 3;
        cv.push(0, 0, Math.cos(a0), Math.sin(a0), Math.cos(a1), Math.sin(a1));
      }
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cv), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      const ids = { p, U, vao, corner, centre: gl.createBuffer(), info: gl.createBuffer(), fire: gl.createBuffer() };
      gl.bindBuffer(gl.ARRAY_BUFFER, ids.centre);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(1, 1);
      gl.bindBuffer(gl.ARRAY_BUFFER, ids.info);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.vertexAttribDivisor(2, 1);
      gl.bindBuffer(gl.ARRAY_BUFFER, ids.fire);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(3, 1);
      gl.bindVertexArray(null);
      R = ids;
      uploadAll();
    }

    // the whole CPU state to the GPU (after build, layout or a restore)
    function uploadAll() {
      if (!R || !view) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, R.centre);
      gl.bufferData(gl.ARRAY_BUFFER, view.c, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, R.info);
      gl.bufferData(gl.ARRAY_BUFFER, info, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, R.fire);
      gl.bufferData(gl.ARRAY_BUFFER, st.fl, gl.DYNAMIC_DRAW);
      st.take();
    }

    // static cell centres: lay holds x, y per cell (index layer * E + e), in CSS px of the whole grid
    function layout(o) {
      const L = o.L | 0, E = o.E | 0, N = L * E;
      const W = +o.W, H = +o.H, dpr = +o.dpr || 1, pitch = +o.pitch;
      if (!(N > 0 && W > 0 && H > 0 && dpr > 0 && pitch > 0) || !o.lay || o.lay.length < 2 * N) {
        throw new Error("experts-gl: layout needs L, E, lay (x, y per cell), W, H, dpr and pitch");
      }
      if (!st || st.N !== N) { st = store(N); info = new Uint8Array(4 * N); }
      const c = new Float32Array(2 * N);
      let maxY = 0;
      for (let k = 0; k < 2 * N; k++) c[k] = o.lay[k];
      for (let i = 0; i < N; i++) maxY = Math.max(maxY, c[2 * i + 1]);
      const prev = view ? view.scroll : 0;
      view = { L, E, N, W, H, dpr, pitch, c, scroll: 0, gridH: maxY + pitch * RADIUS, pw: Math.round(W * dpr), ph: Math.round(H * dpr) };
      canvas.width = view.pw;
      canvas.height = view.ph;
      canvas.style.width = W + "px";
      canvas.style.height = H + "px";
      scroll(prev);
      if (!R && !lost) build();
      else uploadAll();
    }

    // moves the picture; the canvas stays viewport-sized
    function scroll(y) {
      if (!view) return 0;
      const max = Math.max(0, view.gridH - view.H);
      view.scroll = Math.min(max, Math.max(0, +y || 0));
      return view.scroll;
    }

    // base level 0..1, tier 0..3 and card 0..15 per cell; cols = { tier: [4 colours], card: [colours, optional] }
    function base(lv, tier, card, cols) {
      if (!st) throw new Error("experts-gl: base before layout");
      const N = st.N;
      if (lv.length !== N || tier.length !== N || card.length !== N) throw new Error("experts-gl: base needs one value per cell");
      if (!cols || !Array.isArray(cols.tier) || cols.tier.length !== 4) throw new Error("experts-gl: base needs 4 tier colours");
      cols.tier.forEach((c, k) => tierRGB.set(rgb(c), 3 * k));
      cardOn.fill(0);
      cardRGB.fill(0);
      (cols.card || []).slice(0, 16).forEach((c, k) => { if (c != null) { cardRGB.set(rgb(c), 3 * k); cardOn[k] = 1; } });
      for (let i = 0; i < N; i++) {
        info[4 * i] = Math.round(clamp01(lv[i]) * 255);
        info[4 * i + 1] = clampInt(tier[i], 0, 3);
        info[4 * i + 2] = clampInt(card[i], 0, 15);
        info[4 * i + 3] = 0;
      }
      if (R && !lost) {
        gl.bindBuffer(gl.ARRAY_BUFFER, R.info);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, info);
      }
    }

    // a pick per cell: indices, levels 0..1, now (ms). CPU only; draw() uploads the changed range
    function flash(idx, lv, now) {
      if (dead || !st) return;
      st.flash(idx, lv, now);
    }

    // two instanced draws: the bodies, then the glow added over them; true while some cell still glows
    function draw(now) {
      if (dead || !view || lost) return false;
      const any = st.tick(now);
      if (!R) return any;
      const d = st.take();
      gl.bindBuffer(gl.ARRAY_BUFFER, R.fire);
      if (d.full) gl.bufferSubData(gl.ARRAY_BUFFER, 0, st.fl);
      else if (d.hi >= d.lo) gl.bufferSubData(gl.ARRAY_BUFFER, 12 * d.lo, st.fl, 3 * d.lo, 3 * (d.hi - d.lo + 1));
      gl.viewport(0, 0, view.pw, view.ph);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(R.p);
      gl.bindVertexArray(R.vao);
      const U = R.U;
      gl.uniform2f(U.uView, view.W, view.H);
      gl.uniform1f(U.uScroll, view.scroll);
      gl.uniform1f(U.uNow, now - st.epoch);
      gl.uniform1f(U.uR, view.pitch * RADIUS);
      gl.uniform1f(U.uHalo, HALO_FRAC * view.pitch * RADIUS);
      gl.uniform3fv(U.uTier, tierRGB);
      gl.uniform3fv(U.uCard, cardRGB);
      gl.uniform1fv(U.uCardOn, cardOn);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.uniform1f(U.uGlow, 0);
      gl.uniform1f(U.uRg, view.pitch * RADIUS * GEOM);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 18, view.N);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.uniform1f(U.uGlow, 1);
      gl.uniform1f(U.uRg, view.pitch * RADIUS * GLOW_GEOM);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 18, view.N);
      gl.disable(gl.BLEND);
      return any;
    }

    const onLost = e => { e.preventDefault(); lost = true; R = null; };
    const onRestored = () => { lost = false; if (view) build(); };
    canvas.addEventListener("webglcontextlost", onLost);
    canvas.addEventListener("webglcontextrestored", onRestored);

    function dispose() {
      if (dead) return;
      dead = true;
      canvas.removeEventListener("webglcontextlost", onLost);
      canvas.removeEventListener("webglcontextrestored", onRestored);
      if (R && !lost && !gl.isContextLost()) {
        for (const b of [R.corner, R.centre, R.info, R.fire]) gl.deleteBuffer(b);
        gl.deleteVertexArray(R.vao);
        gl.deleteProgram(R.p);
      }
      R = null; view = null; st = null; info = null;
    }

    return { layout, scroll, base, flash, draw, dispose };
  }

  return { create, _pure: { fireAt, pickTo, heatRGB, store, rgb, STOPS, RADIUS, RISE_MS, CUT, GLOW_AT, REBASE_MS } };
})();
