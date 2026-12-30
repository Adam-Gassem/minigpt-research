// Part 6: looped transformers. Figures read docs/data/techniques.json.
{
  const { $, loadFailed } = MG;
  const ACC = "var(--accent)", NEG = "var(--neg)", C3 = "var(--c3)";
  const txt = (x, y, t, anchor = "middle", op = 0.6, size = 11, extra = "") =>
    `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" ${extra.includes("fill=") ? "" : 'fill="currentColor"'} fill-opacity="${op}" ${extra}>${t}</text>`;
  const hline = (x1, x2, y, op = 0.08) => `<line x1="${x1}" x2="${x2}" y1="${y}" y2="${y}" stroke="currentColor" stroke-opacity="${op}"/>`;
  const vline = (x, y1, y2, op = 0.08) => `<line x1="${x}" x2="${x}" y1="${y1}" y2="${y2}" stroke="currentColor" stroke-opacity="${op}"/>`;
  const size = (svg) => [svg.clientWidth, svg.clientHeight];
  const observe = (el, fn) => new ResizeObserver(() => fn()).observe(el);
  const signed = (x, d = 4) => (x > 0 ? "+" : "−") + Math.abs(x).toFixed(d);
  // [key, run name, label, distinct blocks, loops]
  const MODELS = [
    ["L4", "fineweb-L4-s0", "L4", 4, 1],
    ["L4x2", "fineweb-L4x2-s0", "L4×2", 4, 2],
    ["L4x4", "fineweb-L4x4-s0", "L4×4", 4, 4],
    ["L2x4", "fineweb-L2x4-s0", "L2×4", 2, 4],
    ["L8", "fineweb-swiglu-s0", "L8 (baseline)", 8, 1],
    ["L16", "fineweb-L16-s0", "L16", 16, 1],
  ];

  // ---------- figure 1: diagram ----------
  const PAL = ["var(--accent)", "var(--neg)", "var(--c3)", "#9b6bd6", "#c9a227", "#d0508a", "#4aa3c7", "#7a8a2e"];
  // Baseline on the left, the chosen model on the right, unrolled; real numbers once the data loads.
  let diagSel = "L4x2", RUNS = {};
  function drawDiagram() {
    const svg = $("loopDiagram"), w = svg.clientWidth;
    if (!w) return;
    const H = 420;
    svg.style.height = `${H}px`;
    const cols = [MODELS.find((m) => m[0] === "L8"), MODELS.find((m) => m[0] === diagSel)];
    const maxN = Math.max(...cols.map((m) => m[3] * m[4])), gap = 3, base = H - 96;
    const cw = w / 2, bh = Math.min(22, (base - 52) / maxN - gap), bw = Math.min(130, cw - 60);
    let s = "";
    cols.forEach(([key, , label, L, Rr], c) => {
      const x = cw * (c + 0.5), n = L * Rr;
      s += txt(x, 16, label, "middle", 0.9, 12.5, 'font-weight="600"');
      s += txt(x, 32, Rr > 1 ? `${L} distinct blocks, applied ${Rr} times` : `${L} distinct blocks`, "middle", 0.55, 10.5);
      for (let i = 0; i < n; i++) {
        const y = base - (i + 1) * (bh + gap), id = i % L, col = L <= PAL.length ? PAL[id] : `hsl(${Math.round((id * 360) / L)}, 55%, 50%)`;
        s += `<rect x="${x - bw / 2}" y="${y}" width="${bw}" height="${bh}" rx="4" fill="${col}" fill-opacity="0.22" stroke="${col}" stroke-opacity="0.8"/>`;
        s += txt(x, y + bh / 2 + 4, `B${id + 1}`, "middle", 0.85, 10);
        if (Rr > 1 && id === 0 && i > 0) s += `<line x1="${x - bw / 2 - 10}" x2="${x + bw / 2 + 10}" y1="${y + bh + gap / 2}" y2="${y + bh + gap / 2}" stroke="currentColor" stroke-opacity="0.35" stroke-dasharray="3 3"/>` + (w < 520 ? "" : txt(x + bw / 2 + 14, y + bh + 4, `loop ${Math.floor(i / L) + 1}`, "start", 0.5, 9.5));
      }
      const r = RUNS[key];
      const lines = [`${(L * 3.21).toFixed(1)}M block parameters`, `${n} block applications per token`];
      if (r) {
        lines.push(`${(r.flops_per_token / 1e9).toFixed(3)} GFLOPs per token`);
        lines.push(`${r.final_bpb.toFixed(4)} bits per byte`);
        if (key !== "L8") lines.push(`${signed(r.final_bpb - RUNS.L8.final_bpb)} vs the baseline`);
      }
      lines.forEach((t, j) => { s += txt(x, base + 18 + j * 15, t, "middle", j >= 3 ? 0.9 : 0.6, j >= 3 ? 11.5 : 10.5, j >= 3 ? 'font-weight="600"' : ""); });
    });
    s += `<line x1="${cw}" x2="${cw}" y1="44" y2="${H - 10}" stroke="currentColor" stroke-opacity="0.1"/>`;
    svg.innerHTML = s;
  }
  observe($("loopDiagram"), drawDiagram);
  const dBtns = [...document.querySelectorAll("#loopPick button")];
  dBtns.forEach((b) => b.addEventListener("click", () => {
    diagSel = b.dataset.m;
    dBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    drawDiagram();
  }));

  function start(D) {
    const byName = Object.fromEntries(D.runs.map((r) => [r.name, r]));
    const runs = Object.fromEntries(MODELS.map(([key, name]) => [key, byName[name]]).filter(([, r]) => r));
    RUNS = runs;
    drawDiagram();
    const blockParams = (r) => r.n_params - 50304 * 512; // minus the tied embedding / output layer

    // table 1: design (from configs, so it shows before the runs finish)
    $("designTable").innerHTML =
      `<thead><tr><th>Model</th><th>Distinct blocks</th><th>Loops</th><th>Block applications</th><th>Block params</th></tr></thead><tbody>` +
      MODELS.map(([key, , label, L, R]) => `<tr${key === "L8" ? ' class="hl"' : ""}><td>${label}</td><td>${L}</td><td>${R}</td><td>${L * R}</td><td>${(L * 3.21).toFixed(1)}M</td></tr>`).join("") +
      "</tbody>";

    const base = runs.L8;
    const have = MODELS.filter(([key]) => runs[key]);
    if (base && have.length > 1)
      $("loopTable").innerHTML =
        `<thead><tr><th>Model</th><th>Val bits per byte</th><th>Δ vs L8</th><th>Block params</th><th>GFLOPs/token</th><th>Tokens/s</th><th>Memory</th></tr></thead><tbody>` +
        have.map(([key, , label]) => {
          const r = runs[key];
          return `<tr${key === "L8" ? ' class="hl"' : ""}><td>${label}</td><td>${r.final_bpb.toFixed(4)}</td><td>${key === "L8" ? "" : signed(r.final_bpb - base.final_bpb)}</td><td>${(blockParams(r) / 1e6).toFixed(1)}M</td><td>${(r.flops_per_token / 1e9).toFixed(3)}</td><td>${Math.round(r.tokens_per_s / 1e3)}k</td><td>${r.peak_mem_gb.toFixed(1)} GB</td></tr>`;
        }).join("") + "</tbody>";

    // figure 2: bpb against FLOPs per token
    function drawFrontier() {
      const svg = $("frontierChart"), [w, h] = size(svg);
      if (!w || have.length < 2) return;
      const l = 56, r = 24, t = 24, b = 36;
      const pts = have.map(([key, , label, L, R]) => ({ key, label, L, R, x: runs[key].flops_per_token / 1e9, y: runs[key].final_bpb }));
      const xmin = Math.min(...pts.map((p) => p.x)) * 0.9, xmax = Math.max(...pts.map((p) => p.x)) * 1.08;
      const ymin = Math.min(...pts.map((p) => p.y)) - 0.01, ymax = Math.max(...pts.map((p) => p.y)) + 0.01;
      const X = (v) => l + ((Math.log(v) - Math.log(xmin)) / (Math.log(xmax) - Math.log(xmin))) * (w - l - r);
      const Y = (v) => t + ((ymax - v) / (ymax - ymin)) * (h - t - b);
      let s = "";
      const ystep = ymax - ymin > 0.08 ? 0.02 : 0.01;
      for (let v = Math.ceil(ymin / ystep) * ystep; v <= ymax + 1e-9; v += ystep) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, v.toFixed(2), "end");
      for (const v of [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]) if (v >= xmin && v <= xmax) s += vline(X(v), t, h - b) + txt(X(v), h - 18, v.toFixed(1));
      s += txt(w - r, h - 3, "training GFLOPs per token (log scale)", "end", 0.5) + txt(l, t - 10, "val bits per byte", "start", 0.55);
      const line = (keys, col) => {
        const ps = keys.map((k) => pts.find((p) => p.key === k)).filter(Boolean).sort((a, b) => a.x - b.x);
        if (ps.length > 1) s += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${ps.map((p) => `${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(" ")}"/>`;
      };
      line(["L4", "L8", "L16"], ACC);
      line(["L4", "L4x2", "L4x4"], NEG);
      for (const p of pts) {
        const col = p.L === 2 ? C3 : p.R > 1 ? NEG : ACC, on = p.key === hover;
        s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="${on ? 8 : 5}" fill="${col}" ${on ? 'stroke="var(--panel)" stroke-width="2"' : ""}/>`;
        s += txt(X(p.x) + 9, Y(p.y) - 8, p.label, "start", 0.9, 11, `fill="${col}"`);
      }
      // readout for the hovered point, as text under the chart
      const p = pts.find((q) => q.key === hover);
      $("frontierInfo").innerHTML = p ? describe(p).map((t, j) => (j === 0 ? `<b>${t}</b>` : t)).join(" · ") : "Hover over or tap a point for its numbers.";
      svg.innerHTML = s;
      svg._pts = pts.map((q) => ({ key: q.key, x: X(q.x), y: Y(q.y) }));
    }
    let hover = null;
    function describe(p) {
      const r = runs[p.key], out = [`${p.label}: ${p.y.toFixed(4)} bits per byte`, `${(blockParams(r) / 1e6).toFixed(1)}M block parameters`, `${p.x.toFixed(3)} GFLOPs per token`, `${Math.round(r.tokens_per_s / 1e3)}k tokens/s`];
      if (p.R > 1 && runs.L4) {
        const distinct = { 2: runs.L8, 4: runs.L16 }[p.R];
        const loopsOf = p.L === 4 && distinct;
        if (loopsOf) {
          const share = (runs.L4.final_bpb - r.final_bpb) / (runs.L4.final_bpb - distinct.final_bpb);
          out.push(`recovers ${Math.round(share * 100)}% of the gain from L4 to ${p.R === 2 ? "L8" : "L16"}, at the same FLOPs`);
        }
      }
      return out;
    }
    const svgF = $("frontierChart");
    const pick = (e) => {
      const rect = svgF.getBoundingClientRect(), mx = e.clientX - rect.left, my = e.clientY - rect.top;
      let best = null, bd = 28;
      for (const q of svgF._pts || []) { const d = Math.hypot(q.x - mx, q.y - my); if (d < bd) { bd = d; best = q.key; } }
      if (best !== hover) { hover = best; drawFrontier(); }
    };
    svgF.addEventListener("pointermove", pick);
    svgF.addEventListener("pointerdown", pick);
    svgF.addEventListener("pointerleave", () => { hover = null; drawFrontier(); });
    observe($("frontierChart"), drawFrontier);
  }

  fetch("data/techniques.json")
    .then((r) => r.json())
    .then(start)
    .catch(loadFailed);
}
