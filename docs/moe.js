// Part 5: mixture of experts. Figures read docs/data/techniques.json.
{
  const { $, esc, loadFailed } = MG;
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
    ["base", "fineweb-swiglu-s0", "Dense baseline", C3, "same compute"],
    ["moe", "fineweb-moe-s0", "MoE, 8 experts, top-2", ACC, ""],
    ["dense", "fineweb-dense-total-s0", "Dense, same total params", NEG, "same parameters"],
  ];

  // ---------- figure 1: diagram ----------
  function drawDiagram() {
    const svg = $("moeDiagram"), [w, h] = size(svg);
    if (!w) return;
    const E = 8, probs = DIAG.tokens[DIAG.t];
    const chosen = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, DIAG.k).map((x) => x[1]).sort((a, b) => a - b);
    const tot = chosen.reduce((a, i) => a + probs[i], 0);
    const cx = w / 2, inY = h - 26, outY = 22, rY = h - 78, eY = h / 2 - 6;
    const ew = Math.min(64, (w - 40) / E - 8), gap = (w - 40 - ew * E) / (E - 1);
    const ex = (i) => 20 + i * (ew + gap) + ew / 2;
    let s = `<defs><marker id="mah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="currentColor" fill-opacity="0.6"/></marker></defs>`;
    s += txt(cx, inY + 16, "token x", "middle", 0.8, 12);
    s += `<rect x="${cx - 50}" y="${rY - 13}" width="100" height="26" rx="7" fill="var(--panel)" stroke="currentColor" stroke-opacity="0.35"/>` + txt(cx, rY + 4, "router", "middle", 0.9, 12);
    s += `<line x1="${cx}" y1="${inY}" x2="${cx}" y2="${rY + 15}" stroke="currentColor" stroke-opacity="0.5" marker-end="url(#mah)"/>`;
    for (let i = 0; i < E; i++) {
      const on = chosen.includes(i), x = ex(i);
      s += `<line x1="${cx}" y1="${rY - 13}" x2="${x}" y2="${eY + 22}" stroke="${on ? ACC : "currentColor"}" stroke-opacity="${on ? 0.8 : 0.12}" stroke-width="${on ? 1.8 : 1}"/>`;
      s += `<rect x="${x - ew / 2}" y="${eY - 20}" width="${ew}" height="40" rx="7" fill="${on ? ACC : "var(--panel)"}" fill-opacity="${on ? 0.16 : 1}" stroke="${on ? ACC : "currentColor"}" stroke-opacity="${on ? 0.8 : 0.25}"/>`;
      s += txt(x, eY + 4, `E${i + 1}`, "middle", on ? 0.95 : 0.45, 12);
      s += txt(x, eY + 36, probs[i].toFixed(2), "middle", on ? 0.9 : 0.4, 10);
      if (on) s += txt(x, eY - 26, `${w < 520 ? "" : "w = "}${(probs[i] / tot).toFixed(2)}`, "middle", 0.85, 10, `fill="${ACC}"`);
      if (on) s += `<line x1="${x}" y1="${eY - 20}" x2="${cx}" y2="${outY + 30}" stroke="${ACC}" stroke-opacity="0.8" stroke-width="1.8"/>`;
    }
    s += `<circle cx="${cx}" cy="${outY + 18}" r="12" fill="var(--bg)" stroke="${ACC}"/>` + txt(cx, outY + 23, "Σ", "middle", 0.9, 13);
    const formula = "y = " + chosen.map((i) => `${(probs[i] / tot).toFixed(2)}·E${i + 1}(x)`).join(" + ");
    if (w < 520) {
      s += txt(8, 14, formula, "start", 0.85, 11);
    } else {
      s += txt(cx + 20, outY + 10, formula, "start", 0.8, 11);
      s += txt(w - 8, 14, `${DIAG.k} of 8 experts run: ${DIAG.k / 2}× the FLOPs of one dense MLP of width 1,408`, "end", 0.5, 10);
      s += txt(8, 14, "numbers under the experts: router probabilities", "start", 0.45, 10);
    }
    svg.innerHTML = s;
  }
  const DIAG = {
    k: 2, t: 0,
    tokens: [
      [0.05, 0.08, 0.31, 0.06, 0.07, 0.29, 0.06, 0.08],
      [0.62, 0.05, 0.04, 0.09, 0.05, 0.06, 0.05, 0.04],
      [0.10, 0.14, 0.12, 0.15, 0.11, 0.13, 0.12, 0.13],
    ],
  };
  observe($("moeDiagram"), drawDiagram);
  const kBtns = [...document.querySelectorAll("#diagK button[data-k]")];
  kBtns.forEach((b) => b.addEventListener("click", () => {
    DIAG.k = +b.dataset.k;
    kBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    drawDiagram();
  }));
  const tBtns = [...document.querySelectorAll("#diagK button[data-t]")];
  tBtns.forEach((b) => b.addEventListener("click", () => {
    DIAG.t = +b.dataset.t;
    tBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    drawDiagram();
  }));

  function start(D) {
    const byName = Object.fromEntries(D.runs.map((r) => [r.name, r]));
    const runs = Object.fromEntries(MODELS.map(([key, name]) => [key, byName[name]]).filter(([, r]) => r));
    const k = {};
    const base = runs.base, moe = runs.moe, dense = runs.dense;
    if (base) Object.assign(k, { activeM: `${(base.n_params / 1e6).toFixed(1)}M` });
    if (moe) Object.assign(k, { totalM: `${Math.round(moe.n_params / 1e6)}M` });
    if (dense && base) Object.assign(k, { denseTotalFlopsX: `${(dense.flops_per_token / base.flops_per_token).toFixed(1)}×` });

    // table 1
    const have = MODELS.filter(([key]) => runs[key]);
    if (base)
      $("moeTable").innerHTML =
        `<thead><tr><th>Model</th><th>Val bits per byte</th><th>Δ</th><th>Total params</th><th>Active params</th><th>GFLOPs/token</th><th>Tokens/s</th><th>Memory</th></tr></thead><tbody>` +
        have.map(([key, , name]) => {
          const r = runs[key];
          return `<tr${key === "moe" ? ' class="hl"' : ""}><td>${name}</td><td>${r.final_bpb.toFixed(4)}</td><td>${key === "base" ? "" : signed(r.final_bpb - base.final_bpb)}</td><td>${(r.n_params / 1e6).toFixed(1)}M</td><td>${(r.n_params_active / 1e6).toFixed(1)}M</td><td>${(r.flops_per_token / 1e9).toFixed(3)}</td><td>${Math.round(r.tokens_per_s / 1e3)}k</td><td>${r.peak_mem_gb.toFixed(1)} GB</td></tr>`;
        }).join("") + "</tbody>";

    // figure 2: difference to the baseline
    function drawCurves() {
      const svg = $("moeCurves"), [w, h] = size(svg);
      const others = ["moe", "dense"].filter((key) => runs[key]);
      if (!w || !base || !others.length) return;
      const l = 56, r = 20, t = 24, b = 34;
      const xs = base.eval.tokens.slice(1), xmax = base.eval.tokens.at(-1);
      const series = others.map((key) => [key, runs[key].eval.bpb.slice(1).map((v, i) => v - base.eval.bpb[i + 1])]);
      const vals = series.flatMap(([, v]) => v);
      const lo = Math.min(-0.01, ...vals) * 1.15, hi = Math.max(0.01, ...vals) * 1.15;
      const X = (v) => l + (v / xmax) * (w - l - r), Y = (v) => t + ((hi - v) / (hi - lo)) * (h - t - b);
      const span = hi - lo, step = span > 0.2 ? 0.05 : span > 0.1 ? 0.02 : span > 0.05 ? 0.01 : 0.005;
      let s = "";
      for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) s += hline(l, w - r, Y(v), Math.abs(v) < 1e-9 ? 0.35 : 0.08) + txt(l - 6, Y(v) + 4, Math.abs(v) < 1e-9 ? "0" : v.toFixed(3).replace("-", "−"), "end");
      for (const v of [0, 1e8, 2e8, 3e8]) s += txt(X(v), h - 14, v ? human(v) : "0");
      s += txt(w - r, h - 2, "training tokens", "end", 0.5) + txt(l, t - 10, "val bpb minus dense baseline", "start", 0.55);
      const COL = { moe: ACC, dense: NEG }, NAME = { moe: "MoE (same compute)", dense: "dense, same total params" };
      series.forEach(([key, v], j) => {
        s += `<polyline data-name="${NAME[key]}" data-vals="${v.map((y) => `${signed(y)} bpb`).join("|")}" data-heads="${xs.map((x) => `${human(x)} tokens`).join("|")}" fill="none" stroke="${COL[key]}" stroke-width="2" points="${v.map((y, i) => `${X(xs[i]).toFixed(1)},${Y(y).toFixed(1)}`).join(" ")}"/>`;
        v.forEach((y, i) => (s += `<circle cx="${X(xs[i])}" cy="${Y(y)}" r="3" fill="${COL[key]}"><title>${NAME[key]}, ${human(xs[i])} tokens: ${signed(y)} bpb</title></circle>`));
        s += txt(w - r - 4, t + 12 + j * 16, `${NAME[key]}: ${signed(runs[key].final_bpb - base.final_bpb)}`, "end", 0.95, 12, `fill="${COL[key]}"`);
      });
      svg.innerHTML = s;
      MG.hover(svg);
    }
    observe($("moeCurves"), drawCurves);

    // figure 3: expert load per layer
    const loads = moe?.diagnostics?.moe_load;
    function drawLoad() {
      const svg = $("loadChart"), [w, h] = size(svg);
      if (!w || !loads) return;
      const L = loads.length, E = loads[0].length;
      const l = 64, r = 12, t = 16, b = 30;
      const cw = (w - l - r) / E, ch = (h - t - b) / L;
      const vmax = Math.max(...loads.flat());
      let s = "";
      loads.forEach((row, i) => {
        s += txt(l - 8, t + ch * (i + 0.5) + 4, `layer ${i + 1}`, "end", 0.6);
        row.forEach((v, e) => {
          const over = v > 1 / E;
          s += `<rect x="${l + e * cw + 1}" y="${t + i * ch + 1}" width="${cw - 2}" height="${ch - 2}" rx="3" fill="${over ? NEG : ACC}" fill-opacity="${(0.1 + 0.85 * Math.abs(v - 1 / E) / Math.max(1e-6, vmax - 1 / E)).toFixed(3)}"><title>${esc(`layer ${i + 1}, expert ${e + 1}: ${(v * 100).toFixed(1)}%`)}</title></rect>`;
          if (cw > 34) s += txt(l + (e + 0.5) * cw, t + (i + 0.5) * ch + 4, `${(v * 100).toFixed(0)}`, "middle", 0.85, 10);
        });
      });
      for (let e = 0; e < E; e++) s += txt(l + (e + 0.5) * cw, h - 12, `E${e + 1}`);
      s += txt(w - r, h - 1, "expert (cells: % of assignments; orange above 12.5%, blue below)", "end", 0.5, 10);
      svg.innerHTML = s;
    }
    observe($("loadChart"), drawLoad);

    // figure 4: imbalance and drops during training
    function drawBalance() {
      const svg = $("balanceChart"), [w, h] = size(svg);
      const d = moe?.diagnostics;
      if (!w || !d?.moe_max_load) return;
      const l = 48, r = 52, t = 22, b = 34, smax = d.step.at(-1);
      const hiL = Math.max(1.5, ...d.moe_max_load) * 1.05, hiD = Math.max(0.05, ...d.moe_dropped) * 1.1;
      const X = (v) => l + (v / smax) * (w - l - r), YL = (v) => t + ((hiL - v) / (hiL - 1)) * (h - t - b), YD = (v) => t + ((hiD - v) / hiD) * (h - t - b);
      let s = "";
      for (let i = 0; i <= 4; i++) {
        const v = 1 + ((hiL - 1) * i) / 4, u = (hiD * i) / 4;
        s += hline(l, w - r, YL(v)) + txt(l - 6, YL(v) + 4, `${v.toFixed(2)}×`, "end", 0.7, 11, `fill="${ACC}"`) + txt(w - r + 6, YD(u) + 4, `${(u * 100).toFixed(0)}%`, "start", 0.7, 11, `fill="${NEG}"`);
      }
      for (const v of [0, 500, 1000, 1500, 2000]) if (v <= smax) s += txt(X(v), h - 14, v);
      s += txt(w - r, h - 2, "training step", "end", 0.5);
      s += `<polyline fill="none" stroke="${ACC}" stroke-width="2" points="${d.moe_max_load.map((v, i) => `${X(d.step[i]).toFixed(1)},${YL(v).toFixed(1)}`).join(" ")}"/>`;
      s += `<polyline fill="none" stroke="${NEG}" stroke-width="2" stroke-dasharray="5 4" points="${d.moe_dropped.map((v, i) => `${X(d.step[i]).toFixed(1)},${YD(v).toFixed(1)}`).join(" ")}"/>`;
      s += txt(l + 6, t - 8, "busiest expert ÷ even share", "start", 0.9, 11, `fill="${ACC}"`) + txt(w - r, t - 8, "dropped assignments", "end", 0.9, 11, `fill="${NEG}"`);
      svg.innerHTML = s;
    }
    observe($("balanceChart"), drawBalance);

    document.querySelectorAll("[data-k]").forEach((el) => {
      if (k[el.dataset.k] != null) el.textContent = k[el.dataset.k];
    });
  }

  fetch("data/techniques.json")
    .then((r) => r.json())
    .then(start)
    .catch(loadFailed);
}
