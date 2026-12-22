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
  function drawDiagram() {
    const svg = $("loopDiagram"), [w, h] = size(svg);
    if (!w) return;
    const cols = [["8 distinct blocks", 8], ["4 blocks × 2", 4], ["2 blocks × 4", 2]];
    const cw = w / 3, bh = Math.min(22, (h - 50) / 8 - 4), bw = Math.min(120, cw - 40);
    let s = "";
    cols.forEach(([name, distinct], c) => {
      const x = cw * (c + 0.5);
      s += txt(x, 16, name, "middle", 0.8, 12);
      for (let i = 0; i < 8; i++) {
        const y = h - 18 - (i + 1) * (bh + 4), id = i % distinct;
        s += `<rect x="${x - bw / 2}" y="${y}" width="${bw}" height="${bh}" rx="5" fill="${PAL[id]}" fill-opacity="0.22" stroke="${PAL[id]}" stroke-opacity="0.8"/>`;
        s += txt(x, y + bh / 2 + 4, `B${id + 1}`, "middle", 0.85, 11);
      }
      s += txt(x, h - 4, `${(distinct * 3.21).toFixed(1)}M block params`, "middle", 0.55, 10);
    });
    svg.innerHTML = s;
  }
  observe($("loopDiagram"), drawDiagram);

  function start(D) {
    const byName = Object.fromEntries(D.runs.map((r) => [r.name, r]));
    const runs = Object.fromEntries(MODELS.map(([key, name]) => [key, byName[name]]).filter(([, r]) => r));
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
        const col = p.L === 2 ? C3 : p.R > 1 ? NEG : ACC;
        s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="5" fill="${col}"><title>${p.label}: ${p.y.toFixed(4)} bpb, ${p.x.toFixed(3)} GFLOPs/token</title></circle>`;
        s += txt(X(p.x) + 8, Y(p.y) - 7, p.label, "start", 0.9, 11, `fill="${col}"`);
      }
      svg.innerHTML = s;
    }
    observe($("frontierChart"), drawFrontier);
  }

  fetch("data/techniques.json")
    .then((r) => r.json())
    .then(start)
    .catch(loadFailed);
}
