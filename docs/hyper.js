// Part 4: hyper-connections. Figures read docs/data/techniques.json.
{
  const { $, esc, onTheme, loadFailed } = MG;
  const ACC = "var(--accent)", NEG = "var(--neg)", C3 = "var(--c3)";
  const txt = (x, y, t, anchor = "middle", op = 0.6, size = 11, extra = "") =>
    `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" ${extra.includes("fill=") ? "" : 'fill="currentColor"'} fill-opacity="${op}" ${extra}>${t}</text>`;
  const hline = (x1, x2, y, op = 0.08, dash = "") => `<line x1="${x1}" x2="${x2}" y1="${y}" y2="${y}" stroke="currentColor" stroke-opacity="${op}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
  const size = (svg) => [svg.clientWidth, svg.clientHeight];
  const observe = (el, fn) => new ResizeObserver(() => fn()).observe(el);
  const human = (x) => {
    const [v, u] = x >= 1e9 ? [x / 1e9, "B"] : x >= 1e6 ? [x / 1e6, "M"] : [x / 1e3, "k"];
    return `${v < 10 ? +v.toFixed(1) : Math.round(v)}${u}`;
  };
  const signed = (x, d = 4) => (x > 0 ? "+" : "−") + Math.abs(x).toFixed(d);
  const MODELS = [
    ["base", "fineweb-swiglu-s0", "Baseline (one stream)", C3],
    ["hc", "fineweb-hc-s0", "HC, 4 streams", NEG],
    ["mhc", "fineweb-mhc-s0", "mHC, 4 streams", ACC],
  ];

  // ---------- figure 2: diagram (no data) ----------
  function drawDiagram() {
    const svg = $("hcDiagram"), [w, h] = size(svg);
    if (!w) return;
    const narrow = w < 560;
    const t = 34, b = h - 26, mid = (t + b) / 2;
    const box = (x, y, bw, bh, label, fill = "var(--panel)") =>
      `<rect x="${x - bw / 2}" y="${y - bh / 2}" width="${bw}" height="${bh}" rx="7" fill="${fill}" stroke="currentColor" stroke-opacity="0.35"/>` + txt(x, y + 4, label, "middle", 0.9, 12);
    const arrow = (x1, y1, x2, y2, op = 0.55, col = "currentColor") =>
      `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-opacity="${op}" stroke-width="1.4" marker-end="url(#ah)"/>`;
    let s = `<defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" fill="currentColor" fill-opacity="0.6"/></marker></defs>`;
    // left: standard residual
    const lx = narrow ? w * 0.2 : w * 0.18;
    s += txt(lx, 16, "standard residual", "middle", 0.7, 12);
    s += arrow(lx, b, lx, t + 6, 0.7);
    const fx = lx + (narrow ? 46 : 70);
    s += box(fx, mid, narrow ? 44 : 60, 30, "F");
    s += arrow(lx, mid + 40, fx, mid + 17) + arrow(fx, mid - 17, lx + 3, mid - 40);
    s += `<circle cx="${lx}" cy="${mid - 40}" r="7" fill="var(--bg)" stroke="currentColor" stroke-opacity="0.6"/>` + txt(lx, mid - 36, "+", "middle", 0.8, 12);
    s += txt(lx, b + 16, "x", "middle", 0.7, 12) + txt(lx, t - 4 + 0, "x + F(x)", "middle", 0.7, 11);
    // right: hyper-connection with 4 streams
    const x0 = narrow ? w * 0.48 : w * 0.45, gap = narrow ? 18 : 30, n = 4;
    const xs = Array.from({ length: n }, (_, i) => x0 + i * gap);
    const xr = xs.at(-1);
    s += txt((xs[0] + xr) / 2 + (narrow ? 30 : 60), 16, "hyper-connection, n = 4", "middle", 0.7, 12);
    const resY = mid + 34, preY = mid + 74, postY = mid - 40;
    xs.forEach((x, i) => {
      s += `<line x1="${x}" y1="${b}" x2="${x}" y2="${resY + 12}" stroke="currentColor" stroke-opacity="0.6" stroke-width="1.4"/>`;
      s += `<line x1="${x}" y1="${resY - 12}" x2="${x}" y2="${postY + 7}" stroke="currentColor" stroke-opacity="0.6" stroke-width="1.4"/>`;
      s += arrow(x, postY - 7, x, t + 6, 0.6);
      s += `<circle cx="${x}" cy="${postY}" r="6" fill="var(--bg)" stroke="currentColor" stroke-opacity="0.6"/>` + txt(x, postY + 4, "+", "middle", 0.8, 11);
      s += txt(x, b + 16, `x${["₁", "₂", "₃", "₄"][i]}`, "middle", 0.7, 11);
    });
    const Fx = xr + (narrow ? 58 : 110);
    // the read taps go under the H_res box
    xs.forEach((x) => (s += `<circle cx="${x}" cy="${preY}" r="2.5" fill="${NEG}"/><line x1="${x}" y1="${preY}" x2="${Fx - 16}" y2="${mid + 5}" stroke="${NEG}" stroke-opacity="0.55" stroke-width="1.2"/>`));
    const rx = xs[0] - 10, rw = xr - xs[0] + 20;
    s += `<rect x="${rx}" y="${resY - 12}" width="${rw}" height="24" rx="6" fill="var(--panel)"/><rect x="${rx}" y="${resY - 12}" width="${rw}" height="24" rx="6" fill="${ACC}" fill-opacity="0.12" stroke="${ACC}" stroke-opacity="0.6"/>` + txt((xs[0] + xr) / 2, resY + 4, "H_res", "middle", 0.9, 11);
    s += box(Fx, mid - 10, narrow ? 44 : 60, 30, "F");
    // H_pre: streams -> F (read), H_post: F -> streams (write)
    xs.forEach((x) => (s += `<line x1="${Fx - 20}" y1="${mid - 25}" x2="${x + 5}" y2="${postY - 3}" stroke="${C3}" stroke-opacity="0.6" stroke-width="1.2"/>`));
    s += txt(Fx, mid + 34, "H_pre reads", "middle", 0.85, 11, `fill="${NEG}"`);
    s += txt(Fx, mid - 50, "H_post writes", "middle", 0.85, 11, `fill="${C3}"`);
    svg.innerHTML = s;
  }

  // ---------- figure 3: simulation of products of mixing matrices ----------
  function randn(rng) {
    const u = 1 - rng(), v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function mulberry(seed) {
    return () => {
      seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const matmul = (A, B) => A.map((row) => B[0].map((_, j) => row.reduce((s, a, k) => s + a * B[k][j], 0)));
  function sinkhorn(L) {
    let M = L.map((r) => r.map(Math.exp));
    for (let it = 0; it < 20; it++) {
      M = M.map((r) => { const s = r.reduce((a, b) => a + b, 0); return r.map((v) => v / s); });
      const cs = M[0].map((_, j) => M.reduce((a, r) => a + r[j], 0));
      M = M.map((r) => r.map((v, j) => v / cs[j]));
    }
    return M;
  }
  const gain = (P) => Math.max(...P.map((r) => r.reduce((s, v) => s + Math.abs(v), 0)));
  const DEPTH = 64, DRAWS = 64, N = 4;
  function simulate(eps) {
    const rng = mulberry(7);
    const hc = Array.from({ length: DEPTH }, () => []), mh = Array.from({ length: DEPTH }, () => []);
    for (let d = 0; d < DRAWS; d++) {
      let P = null, Q = null;
      for (let l = 0; l < DEPTH; l++) {
        const noise = Array.from({ length: N }, () => Array.from({ length: N }, () => eps * randn(rng)));
        const H = noise.map((r, i) => r.map((v, j) => v + (i === j ? 1 : 0)));
        const S = sinkhorn(noise.map((r, i) => r.map((v, j) => v + (i === j ? 0 : -4))));
        P = P ? matmul(H, P) : H;
        Q = Q ? matmul(S, Q) : S;
        hc[l].push(gain(P));
        mh[l].push(gain(Q));
      }
    }
    const q = (arr, p) => { const s = [...arr].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
    const stat = (cols) => cols.map((c) => [q(c, 0.1), c.reduce((a, b) => a + b, 0) / c.length, q(c, 0.9)]);
    return { hc: stat(hc), mhc: stat(mh) };
  }
  let sim = null;
  function drawExplode() {
    const svg = $("explodeChart"), [w, h] = size(svg);
    if (!w || !sim) return;
    const l = 52, r = 16, t = 20, b = 34;
    const all = sim.hc.flatMap((v) => v);
    const lo = Math.log10(0.5), hi = Math.log10(Math.max(4, ...all) * 1.2);
    const X = (d) => l + ((d - 1) / (DEPTH - 1)) * (w - l - r);
    const Y = (v) => t + ((hi - Math.log10(Math.max(v, 1e-3))) / (hi - lo)) * (h - t - b);
    let s = "";
    for (let e = Math.ceil(lo); e <= hi; e++)
      for (const m of [1, 2, 5]) {
        const v = m * 10 ** e;
        if (Math.log10(v) < lo || Math.log10(v) > hi) continue;
        s += hline(l, w - r, Y(v), v === 1 ? 0.3 : 0.08) + txt(l - 6, Y(v) + 4, v >= 1000 ? `${v / 1000}k` : v, "end");
      }
    for (const d of [1, 16, 32, 48, 64]) s += txt(X(d), h - 14, d);
    s += txt(w - r, h - 2, "sublayers (depth)", "end", 0.5);
    s += `<line x1="${X(16)}" x2="${X(16)}" y1="${t}" y2="${h - b}" stroke="currentColor" stroke-opacity="0.4" stroke-dasharray="3 3"/>` + txt(X(16) + 4, t + 10, "our model", "start", 0.6);
    for (const [key, col, name] of [["hc", NEG, "unconstrained (HC)"], ["mhc", ACC, "doubly stochastic (mHC)"]]) {
      const st = sim[key];
      const band = st.map((v, i) => `${X(i + 1).toFixed(1)},${Y(v[2]).toFixed(1)}`).concat(st.map((v, i) => `${X(i + 1).toFixed(1)},${Y(v[0]).toFixed(1)}`).reverse());
      s += `<polygon points="${band.join(" ")}" fill="${col}" fill-opacity="0.12"/>`;
      s += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${st.map((v, i) => `${X(i + 1).toFixed(1)},${Y(v[1]).toFixed(1)}`).join(" ")}"/>`;
      const last = st.at(-1)[1];
      s += txt(w - r - 4, Y(last) + (key === "hc" ? -8 : 16), `${name}: ${last.toFixed(last > 100 ? 0 : 2)}`, "end", 0.95, 12, `fill="${col}"`);
    }
    s += txt(l, t - 6, "forward Amax gain (log scale)", "start", 0.55);
    svg.innerHTML = s;
  }
  function updateSim() {
    const eps = +$("epsSlider").value / 100;
    $("epsOut").textContent = eps.toFixed(2);
    sim = simulate(eps);
    drawExplode();
  }
  $("epsSlider").addEventListener("input", updateSim);
  updateSim();
  observe($("explodeChart"), drawExplode);
  observe($("hcDiagram"), drawDiagram);

  // ---------- figures from runs ----------
  function start(D) {
    const byName = Object.fromEntries(D.runs.map((r) => [r.name, r]));
    const runs = Object.fromEntries(MODELS.map(([k, name]) => [k, byName[name]]).filter(([, r]) => r));
    const k = {};
    const base = runs.base;
    const rms = (r) => r.diagnostics?.block_rms?.at(-1);
    if (base && rms(base)) Object.assign(k, { rmsFirst: rms(base)[0].toFixed(1), rmsLast: rms(base).at(-1).toFixed(1) });
    if (base) Object.assign(k, { baseBpb: base.final_bpb.toFixed(3), baseTok: `${Math.round(base.tokens_per_s / 1e3)}k`, baseMem: `${base.peak_mem_gb.toFixed(1)} GB` });
    const amaxMax = (r) => (r.diagnostics?.amax_fwd ? Math.max(...r.diagnostics.amax_fwd) : null);
    for (const key of ["hc", "mhc"]) {
      const r = runs[key];
      if (!r) continue;
      k[`${key}Bpb`] = r.final_bpb.toFixed(3);
      if (key === "hc") {
        Object.assign(k, { hcTok: `${Math.round(r.tokens_per_s / 1e3)}k`, hcMem: `${r.peak_mem_gb.toFixed(1)} GB`, hcAmaxMax: amaxMax(r)?.toFixed(2) });
        if (base) Object.assign(k, { hcSlow: `${Math.round((1 - r.tokens_per_s / base.tokens_per_s) * 100)}%`, hcExtra: `${((r.n_params - base.n_params) / 1e6).toFixed(2)}M` });
      }
    }

    // figure 1: residual RMS per block
    const withRms = MODELS.filter(([key]) => runs[key] && rms(runs[key]));
    function drawRms() {
      const svg = $("rmsChart"), [w, h] = size(svg);
      if (!w || !withRms.length) return;
      const l = 40, r = 12, t = 26, b = 30, L = rms(runs[withRms[0][0]]).length;
      const vmax = Math.max(...withRms.flatMap(([key]) => rms(runs[key]))) * 1.1;
      const gw = (w - l - r) / L, bw = Math.min(16, (gw - 8) / withRms.length);
      const Y = (v) => t + (1 - v / vmax) * (h - t - b);
      let s = "";
      for (let v = 0; v <= vmax; v += vmax > 30 ? 10 : 5) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, v, "end");
      for (let i = 0; i < L; i++) {
        s += txt(l + gw * (i + 0.5), h - 12, i + 1);
        withRms.forEach(([key, , name, col], j) => {
          const v = rms(runs[key])[i], x = l + gw * (i + 0.5) + (j - (withRms.length - 1) / 2) * bw - bw / 2;
          s += `<rect x="${x}" y="${Y(v)}" width="${bw - 1}" height="${Y(0) - Y(v)}" fill="${col}" rx="2"><title>${name}, block ${i + 1}: ${v.toFixed(2)}</title></rect>`;
        });
      }
      s += txt(w - r, h - 1, "block", "end", 0.5);
      withRms.forEach(([, , name, col], j) => (s += `<rect x="${l + 4}" y="${t - 18 + 0}" width="0" height="0"/>` + txt(l + 6 + j * 150, t - 10, `■ ${name}`, "start", 0.9, 11, `fill="${col}"`)));
      svg.innerHTML = s;
    }
    observe($("rmsChart"), drawRms);

    // table 1
    const have = MODELS.filter(([key]) => runs[key]);
    if (base)
      $("hcTable").innerHTML =
        `<thead><tr><th>Model</th><th>Val bits per byte</th><th>Δ</th><th>Params</th><th>Tokens/s</th><th>Memory</th><th>Max Amax</th></tr></thead><tbody>` +
        have.map(([key, , name]) => {
          const r = runs[key], a = amaxMax(r);
          return `<tr><td>${name}</td><td>${r.final_bpb.toFixed(4)}</td><td>${key === "base" ? "" : signed(r.final_bpb - base.final_bpb)}</td><td>${(r.n_params / 1e6).toFixed(1)}M</td><td>${Math.round(r.tokens_per_s / 1e3)}k</td><td>${r.peak_mem_gb.toFixed(1)} GB</td><td>${a ? a.toFixed(3) : key === "base" ? "1" : ""}</td></tr>`;
        }).join("") + "</tbody>";

    // figure 4: difference to the baseline during training
    function drawCurves() {
      const svg = $("hcCurves"), [w, h] = size(svg);
      if (!w || !base) return;
      const others = ["hc", "mhc"].filter((key) => runs[key]);
      if (!others.length) return;
      const l = 56, r = 20, t = 24, b = 34;
      const xs = base.eval.tokens.slice(1), xmax = base.eval.tokens.at(-1);
      const series = others.map((key) => [key, runs[key].eval.bpb.slice(1).map((v, i) => v - base.eval.bpb[i + 1])]);
      const vals = series.flatMap(([, v]) => v);
      const lo = Math.min(-0.01, ...vals) * 1.15, hi = Math.max(0.01, ...vals) * 1.15;
      const X = (v) => l + (v / xmax) * (w - l - r), Y = (v) => t + ((hi - v) / (hi - lo)) * (h - t - b);
      const step = (hi - lo) / 5 > 0.02 ? 0.02 : (hi - lo) / 5 > 0.01 ? 0.01 : 0.005;
      let s = "";
      for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) s += hline(l, w - r, Y(v), Math.abs(v) < 1e-9 ? 0.35 : 0.08) + txt(l - 6, Y(v) + 4, Math.abs(v) < 1e-9 ? "0" : v.toFixed(3).replace("-", "−"), "end");
      for (const v of [0, 1e8, 2e8, 3e8]) s += txt(X(v), h - 14, v ? human(v) : "0");
      s += txt(w - r, h - 2, "training tokens", "end", 0.5) + txt(l, t - 10, "val bpb minus baseline", "start", 0.55);
      const COL = { hc: NEG, mhc: ACC }, NAME = { hc: "HC", mhc: "mHC" };
      series.forEach(([key, v], j) => {
        s += `<polyline data-name="${NAME[key]}" data-vals="${v.map((y) => `${signed(y)} bpb`).join("|")}" data-heads="${xs.map((x) => `${human(x)} tokens`).join("|")}" fill="none" stroke="${COL[key]}" stroke-width="2" points="${v.map((y, i) => `${X(xs[i]).toFixed(1)},${Y(y).toFixed(1)}`).join(" ")}"/>`;
        v.forEach((y, i) => (s += `<circle cx="${X(xs[i])}" cy="${Y(y)}" r="3" fill="${COL[key]}"><title>${NAME[key]}, ${human(xs[i])} tokens: ${signed(y)} bpb</title></circle>`));
        s += txt(w - r - 4, t + 12 + j * 16, `${NAME[key]}: ${signed(runs[key].final_bpb - base.final_bpb)} (final, full val)`, "end", 0.95, 12, `fill="${COL[key]}"`);
      });
      svg.innerHTML = s;
      MG.hover(svg);
    }
    observe($("hcCurves"), drawCurves);

    // figures 5 and 7: Amax during training
    const drawAmax = () => amaxChart("amaxChart", runs);
    function amaxChart(id, runs) {
      const svg = $(id), [w, h] = size(svg);
      const keys = ["hc", "mhc"].filter((key) => runs[key]?.diagnostics?.amax_fwd);
      if (!w || !keys.length) return;
      const l = 52, r = 16, t = 22, b = 34;
      const steps = runs[keys[0]].diagnostics.step, smax = steps.at(-1);
      const vals = keys.flatMap((key) => [...runs[key].diagnostics.amax_fwd, ...runs[key].diagnostics.amax_bwd]);
      const lo = Math.min(0.95, ...vals), hi = Math.max(1.05, ...vals) * 1.02;
      const logScale = hi / lo > 5; // gains spanning orders of magnitude: log axis
      const f = logScale ? Math.log10 : (v) => v;
      const X = (v) => l + (v / smax) * (w - l - r), Y = (v) => t + ((f(hi) - f(v)) / (f(hi) - f(lo))) * (h - t - b);
      let s = "";
      const ticks = logScale
        ? [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000].filter((v) => v >= lo && v <= hi)
        : Array.from({ length: 6 }, (_, i) => lo + ((hi - lo) * i) / 5);
      for (const v of ticks) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, logScale ? v : v.toFixed(2), "end");
      if (logScale) s += txt(l, t - 8, "Amax gain (log scale)", "start", 0.55);
      s += hline(l, w - r, Y(1), 0.35, "4 3");
      for (const v of [0, 500, 1000, 1500, 2000]) if (v <= smax) s += txt(X(v), h - 14, v);
      s += txt(w - r, h - 2, "training step", "end", 0.5);
      const COL = { hc: NEG, mhc: ACC }, NAME = { hc: "HC", mhc: "mHC" };
      keys.forEach((key, j) => {
        const d = runs[key].diagnostics;
        for (const [arr, dash] of [[d.amax_fwd, ""], [d.amax_bwd, "5 4"]])
          s += `<polyline fill="none" stroke="${COL[key]}" stroke-width="2" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${arr.map((v, i) => `${X(d.step[i]).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
        s += txt(w - r - 4, t + 12 + j * 16, `${NAME[key]}: max ${Math.max(...d.amax_fwd).toFixed(3)} fwd, ${Math.max(...d.amax_bwd).toFixed(3)} bwd`, "end", 0.95, 12, `fill="${COL[key]}"`);
      });
      svg.innerHTML = s;
    }
    observe($("amaxChart"), drawAmax);

    // depth study: 24 blocks
    const deep = Object.fromEntries([["base", "fineweb-deep-base-s0"], ["hc", "fineweb-deep-hc-s0"], ["mhc", "fineweb-deep-mhc-s0"]].map(([key, name]) => [key, byName[name]]).filter(([, r]) => r));
    if (deep.base && (deep.hc || deep.mhc)) {
      $("deep").hidden = false;
      $("deepToc").hidden = false;
      const names = { base: "24 blocks, one stream", hc: "24 blocks, HC", mhc: "24 blocks, mHC" };
      $("deepTable").innerHTML =
        `<thead><tr><th>Model</th><th>Val bits per byte</th><th>Δ</th><th>Params</th><th>Tokens/s</th><th>Max Amax</th></tr></thead><tbody>` +
        ["base", "hc", "mhc"].filter((key) => deep[key]).map((key) => {
          const r = deep[key], a = amaxMax(r);
          return `<tr><td>${names[key]}</td><td>${r.final_bpb.toFixed(4)}</td><td>${key === "base" ? "" : signed(r.final_bpb - deep.base.final_bpb)}</td><td>${(r.n_params / 1e6).toFixed(1)}M</td><td>${Math.round(r.tokens_per_s / 1e3)}k</td><td>${a ? a.toFixed(3) : key === "base" ? "1" : ""}</td></tr>`;
        }).join("") + "</tbody>";
      observe($("deepAmaxChart"), () => amaxChart("deepAmaxChart", deep));
    }

    // figure 6: mean mixing matrices
    const grid = $("mixGrid");
    let html = "";
    for (const key of ["hc", "mhc"]) {
      const mats = runs[key]?.diagnostics?.res_mean;
      if (!mats) continue;
      html += `<div class="mixrow">${key === "hc" ? "HC (unconstrained)" : "mHC (doubly stochastic)"}</div>`;
      const vmax = Math.max(...mats.flat(2).map(Math.abs));
      mats.forEach((m, i) => {
        const n = m.length, c = 14;
        let svg = `<svg viewBox="0 0 ${n * c} ${n * c}" role="img" aria-label="mixing matrix">`;
        m.forEach((row, a) => row.forEach((v, b) => {
          const col = v < 0 ? NEG : ACC;
          svg += `<rect x="${b * c}" y="${a * c}" width="${c - 1}" height="${c - 1}" fill="${col}" fill-opacity="${(0.08 + 0.92 * Math.abs(v) / vmax).toFixed(3)}"><title>${esc(`${i % 2 ? "MLP" : "attention"} ${Math.floor(i / 2) + 1}: stream ${b + 1} → ${a + 1}: ${v.toFixed(3)}`)}</title></rect>`;
        }));
        html += `<div class="mixcell">${svg}</svg>${i % 2 ? "M" : "A"}${Math.floor(i / 2) + 1}</div>`;
      });
    }
    grid.innerHTML = html;

    document.querySelectorAll("[data-k]").forEach((el) => {
      if (k[el.dataset.k] != null) el.textContent = k[el.dataset.k];
    });
    onTheme(() => {});
  }

  fetch("data/techniques.json")
    .then((r) => r.json())
    .then(start)
    .catch(loadFailed);
}
