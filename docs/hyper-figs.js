// Part 4: explanatory figures (residual paths, Sinkhorn iterations). Toy numbers, computed here.
{
  const { $ } = MG;
  const ACC = "var(--accent)";
  const T = (x, y, t, o = {}) =>
    `<text x="${x}" y="${y}" font-size="${o.size ?? 11}" text-anchor="${o.anchor ?? "middle"}" fill="${o.fill ?? "currentColor"}" fill-opacity="${o.op ?? 0.75}"${o.weight ? ` font-weight="${o.weight}"` : ""}${o.mono ? ' font-family="var(--mono)"' : ""}>${t}</text>`;
  const fit = (svg, h) => { if (svg.style.height !== `${h}px`) svg.style.height = `${h}px`; };
  const watch = (el, fn) => new ResizeObserver(() => fn()).observe(el);

  // ---------- Figure 1: paths through 16 sublayers ----------
  const L = 16;
  const binom = (n, k) => { let r = 1; for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i; return r; };
  function drawPaths() {
    const svg = $("pathChart"), w = svg.clientWidth, h = svg.clientHeight;
    if (!w) return;
    const sc = +$("jacSlider").value / 100;
    $("jacOut").textContent = sc.toFixed(2);
    const counts = [...Array(L + 1)].map((_, k) => binom(L, k));
    const weights = counts.map((c, k) => c * sc ** k);
    const cs = counts.reduce((a, b) => a + b, 0), ws = weights.reduce((a, b) => a + b, 0);
    const cn = counts.map((c) => c / cs), wn = weights.map((v) => v / ws);
    const l = 44, r = 12, t = 24, b = 34, gw = (w - l - r) / (L + 1);
    const vmax = Math.max(...cn, ...wn), Y = (v) => t + (1 - v / vmax) * (h - t - b);
    let s = "";
    for (const v of [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1].filter((v) => v <= vmax + 1e-9 && (vmax < 0.35 || v * 10 % 2 === 0)))
      s += `<line x1="${l}" x2="${w - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="0.08"/>` + T(l - 6, Y(v) + 4, `${Math.round(v * 100)}%`, { anchor: "end", size: 10, op: 0.6 });
    for (let k = 0; k <= L; k++) {
      const x = l + k * gw;
      s += `<rect x="${x + gw * 0.12}" y="${Y(cn[k])}" width="${gw * 0.36}" height="${Y(0) - Y(cn[k])}" rx="1.5" fill="currentColor" fill-opacity="0.28"/>`;
      s += `<rect x="${x + gw * 0.5}" y="${Y(wn[k])}" width="${gw * 0.36}" height="${Y(0) - Y(wn[k])}" rx="1.5" fill="${ACC}" fill-opacity="0.85"/>`;
      if (w > 560 || k % 2 === 0) s += T(x + gw / 2, h - b + 14, k, { size: 10, op: 0.65 });
    }
    s += T(w - r, h - 4, "sublayers on the path (0 = the identity path)", { anchor: "end", size: 10, op: 0.5 });
    const mean = wn.reduce((a, v, k) => a + v * k, 0);
    s += `<rect x="${w - r - 230}" y="6" width="10" height="10" fill="currentColor" fill-opacity="0.28"/>` + T(w - r - 216, 15, "share of paths", { anchor: "start", size: 10.5 });
    s += `<rect x="${w - r - 120}" y="6" width="10" height="10" fill="${ACC}" fill-opacity="0.85"/>` + T(w - r - 106, 15, "share of gradient", { anchor: "start", size: 10.5 });
    s += T(l + 4, 15, `mean gradient path: ${mean.toFixed(1)} of 16 sublayers`, { anchor: "start", size: 10.5, op: 0.7 });
    svg.innerHTML = s;
  }
  $("jacSlider").addEventListener("input", drawPaths);
  watch($("pathChart"), drawPaths);

  // ---------- Figure 5: Sinkhorn on a 4x4 matrix, step by step ----------
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const normRows = (m) => m.map((row) => { const s = row.reduce((a, b) => a + b, 0); return row.map((v) => v / s); });
  const normCols = (m) => m.map((row) => row.map((v, j) => v / m.reduce((a, r) => a + r[j], 0)));
  const sumsErr = (m) => {
    const rs = m.map((r) => r.reduce((a, b) => a + b, 0)), cs = m[0].map((_, j) => m.reduce((a, r) => a + r[j], 0));
    return Math.max(...rs.map((v) => Math.abs(v - 1)), ...cs.map((v) => Math.abs(v - 1)));
  };
  const SK = { raw: null, scale: 1.6, M: null, steps: 0, err: [], last: "exp(logits)" };
  function skNew() { SK.raw = [...Array(4)].map(() => [...Array(4)].map(() => rnd() * 2 - 1)); skReset(); }
  function skReset() {
    SK.M = SK.raw.map((r) => r.map((v) => Math.exp(v * SK.scale)));
    SK.steps = 0; SK.err = [sumsErr(SK.M)]; SK.last = "exp(logits): rows and columns have arbitrary sums";
  }
  function skStep(kind) {
    SK.M = kind === "rows" ? normRows(SK.M) : normCols(SK.M);
    SK.steps += 1; SK.err.push(sumsErr(SK.M));
    SK.last = kind === "rows" ? "rows divided by their sums: rows are 1, columns are off" : "columns divided by their sums: columns are 1, rows nearly so";
  }
  function drawSink() {
    const svg = $("sinkChart"), w = svg.clientWidth;
    if (!w || !SK.M) return;
    const narrow = w < 640, cell = narrow ? Math.min(62, (w - 70) / 4) : 62, mw = cell * 4;
    const H = narrow ? mw + 60 + 190 : mw + 70;
    fit(svg, H);
    let s = "";
    const m = SK.M, vmax = Math.max(...m.flat()), ox = narrow ? (w - mw - 44) / 2 + 10 : 40, oy = 34;
    s += T(ox, 16, SK.last, { anchor: "start", size: 11, op: 0.75, weight: 600 });
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        const v = m[i][j];
        s += `<rect x="${ox + j * cell}" y="${oy + i * cell}" width="${cell - 3}" height="${cell - 3}" rx="4" fill="${ACC}" fill-opacity="${(0.06 + 0.82 * (v / vmax)).toFixed(3)}"/>`;
        s += T(ox + j * cell + (cell - 3) / 2, oy + i * cell + cell / 2 + 3, v.toFixed(v >= 10 ? 1 : 2), { size: 11, op: 0.9 });
      }
      const rs = m[i].reduce((a, b) => a + b, 0), ok = Math.abs(rs - 1) < 5e-3;
      s += T(ox + mw + 6, oy + i * cell + cell / 2 + 3, rs.toFixed(2), { anchor: "start", size: 11, op: ok ? 0.95 : 0.55, fill: ok ? "var(--c3)" : "currentColor", weight: ok ? 600 : 400 });
    }
    for (let j = 0; j < 4; j++) {
      const cs = m.reduce((a, r) => a + r[j], 0), ok = Math.abs(cs - 1) < 5e-3;
      s += T(ox + j * cell + (cell - 3) / 2, oy + mw + 14, cs.toFixed(2), { size: 11, op: ok ? 0.95 : 0.55, fill: ok ? "var(--c3)" : "currentColor", weight: ok ? 600 : 400 });
    }
    s += T(ox + mw + 6, oy - 6, "Σ row", { anchor: "start", size: 9.5, op: 0.5 }) + T(ox - 4, oy + mw + 14, "Σ col", { anchor: "end", size: 9.5, op: 0.5 });
    // convergence
    const gx = narrow ? 44 : ox + mw + 110, gy = narrow ? oy + mw + 60 : oy, gw = w - gx - 10, gh = narrow ? 140 : mw;
    s += T(gx - (narrow ? 34 : 0), gy - 14, "largest |sum − 1| after each half-step (log scale)", { anchor: "start", size: 11, op: 0.65, weight: 600 });
    const lo = -8, hi = 2, n = Math.max(12, SK.err.length - 1);
    const GX = (i) => gx + (i / n) * gw, GY = (v) => gy + gh * (1 - (Math.log10(Math.max(v, 1e-8)) - lo) / (hi - lo));
    for (let e = lo; e <= hi; e += 3) s += `<line x1="${gx}" x2="${gx + gw}" y1="${GY(10 ** e)}" y2="${GY(10 ** e)}" stroke="currentColor" stroke-opacity="0.08"/>` + T(gx - 4, GY(10 ** e) + 3.5, `1e${e}`, { anchor: "end", size: 9.5, op: 0.5 });
    s += `<polyline fill="none" stroke="${ACC}" stroke-width="2" points="${SK.err.map((v, i) => `${GX(i)},${GY(v)}`).join(" ")}"/>`;
    SK.err.forEach((v, i) => { s += `<circle cx="${GX(i)}" cy="${GY(v)}" r="2.6" fill="${ACC}"/>`; });
    s += T(gx + gw, gy + gh + 14, `${SK.steps} half-steps`, { anchor: "end", size: 9.5, op: 0.55 });
    svg.innerHTML = s;
  }
  skNew();
  watch($("sinkChart"), drawSink);
  $("skRows").addEventListener("click", () => { skStep("rows"); drawSink(); });
  $("skCols").addEventListener("click", () => { skStep("cols"); drawSink(); });
  $("skMany").addEventListener("click", () => { for (let i = 0; i < 10; i++) { skStep("rows"); skStep("cols"); } drawSink(); });
  $("skNew").addEventListener("click", () => { skNew(); drawSink(); });
  $("skScale").addEventListener("input", (e) => { SK.scale = +e.target.value; $("skScaleOut").textContent = SK.scale.toFixed(1); skReset(); drawSink(); });
  $("skScaleOut").textContent = SK.scale.toFixed(1);
}
