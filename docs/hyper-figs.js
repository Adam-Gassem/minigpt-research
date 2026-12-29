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

  // ---------- Figure 5: Sinkhorn on a 4x4 matrix ----------
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const logits = [...Array(4)].map(() => [...Array(4)].map(() => (rnd() * 2 - 1) * 1.6));
  const normRows = (m) => m.map((row) => { const s = row.reduce((a, b) => a + b, 0); return row.map((v) => v / s); });
  const normCols = (m) => m.map((row, i) => row.map((v, j) => v / m.reduce((a, r) => a + r[j], 0)));
  const E = logits.map((row) => row.map(Math.exp));
  const stages = [["exp(logits)", E], ["rows ÷ row sums", normRows(E)], ["columns ÷ column sums", normCols(normRows(E))]];
  let M = E;
  for (let i = 0; i < 20; i++) M = normCols(normRows(M));
  stages.push(["after 20 rounds", M]);

  function drawSink() {
    const svg = $("sinkChart"), w = svg.clientWidth;
    if (!w) return;
    const narrow = w < 700, per = narrow ? 2 : 4, rows = Math.ceil(stages.length / per);
    const pw = w / per, cell = Math.min(38, (pw - 54) / 4), ph = cell * 4 + 78;
    fit(svg, rows * ph + 8);
    let s = "";
    stages.forEach(([title, m], k) => {
      const ox = (k % per) * pw + (pw - cell * 4 - 40) / 2, oy = Math.floor(k / per) * ph + 28;
      const vmax = Math.max(...m.flat());
      s += T(ox + cell * 2 + 20, oy - 12, `${"①②③④"[k]} ${title}`, { size: 11, op: 0.85, weight: 600 });
      for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
          const v = m[i][j];
          s += `<rect x="${ox + j * cell}" y="${oy + i * cell}" width="${cell - 2}" height="${cell - 2}" rx="3" fill="${ACC}" fill-opacity="${(0.08 + 0.8 * (v / vmax)).toFixed(3)}"/>`;
          s += T(ox + j * cell + (cell - 2) / 2, oy + i * cell + cell / 2 + 2, v.toFixed(2), { size: cell < 34 ? 8.5 : 9.5, op: 0.85 });
        }
        const rs = m[i].reduce((a, b) => a + b, 0), ok = Math.abs(rs - 1) < 5e-3;
        s += T(ox + cell * 4 + 4, oy + i * cell + cell / 2 + 2, rs.toFixed(2), { anchor: "start", size: 9.5, op: ok ? 0.9 : 0.55, fill: ok ? "var(--c3)" : "currentColor", weight: ok ? 600 : 400 });
      }
      for (let j = 0; j < 4; j++) {
        const csum = m.reduce((a, r) => a + r[j], 0), ok = Math.abs(csum - 1) < 5e-3;
        s += T(ox + j * cell + (cell - 2) / 2, oy + cell * 4 + 12, csum.toFixed(2), { size: 9.5, op: ok ? 0.9 : 0.55, fill: ok ? "var(--c3)" : "currentColor", weight: ok ? 600 : 400 });
      }
    });
    s += T(w - 6, rows * ph + 2, "row sums at the right, column sums below; green = 1", { anchor: "end", size: 10, op: 0.5 });
    svg.innerHTML = s;
  }
  watch($("sinkChart"), drawSink);
}
