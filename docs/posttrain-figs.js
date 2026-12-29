// Part 7: explanatory figures. The pipeline and PPO-clip figures are drawn from formulas;
// the GRPO group, the DPO pair, the error table and the answer distribution are real samples
// exported by minigpt.techniques_report (posttrain_examples).
{
  const { $, esc } = MG;
  const ACC = "var(--accent)", NEG = "var(--neg)", C3 = "var(--c3)", C4 = "#4aa3c7";
  const T = (x, y, t, o = {}) =>
    `<text x="${x}" y="${y}" font-size="${o.size ?? 11}" text-anchor="${o.anchor ?? "middle"}" fill="${o.fill ?? "currentColor"}" fill-opacity="${o.op ?? 0.75}"${o.weight ? ` font-weight="${o.weight}"` : ""}${o.mono ? ' font-family="var(--mono)"' : ""}>${t}</text>`;
  const R = (x, y, w, h, col, op = 0.15, rx = 6, sop = 0.7) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${col}" fill-opacity="${op}" stroke="${col}" stroke-opacity="${sop}"/>`;
  const L = (x1, y1, x2, y2, col = "currentColor", op = 0.35, o = {}) =>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-opacity="${op}" stroke-width="${o.w ?? 1}"${o.dash ? ` stroke-dasharray="${o.dash}"` : ""}${o.arrow ? ` marker-end="url(#${o.arrow})"` : ""}/>`;
  const marker = (id) =>
    `<defs><marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" fill-opacity="0.6"/></marker></defs>`;
  const fit = (svg, h) => { if (svg.style.height !== `${h}px`) svg.style.height = `${h}px`; };
  const watch = (el, fn) => new ResizeObserver(() => fn()).observe(el);

  // ---------- Figure 1: the three families ----------
  function drawPipe() {
    const svg = $("pipeDiagram");
    if (svg.parentElement.clientWidth < 640) svg.style.minWidth = "700px";
    const w = svg.clientWidth;
    if (!w) return;
    const W = Math.max(w, 760);
    svg.setAttribute("viewBox", `0 0 ${W} 250`);
    svg.setAttribute("preserveAspectRatio", "xMinYMin meet");
    fit(svg, Math.round(250 * (w / W)));
    const box = (x, y, bw, t, sub, col, op = 0.12) =>
      R(x, y - 19, bw, 38, col, op, 7) + T(x + bw / 2, y - 2, t, { op: 0.92, size: 12, weight: 600 }) + T(x + bw / 2, y + 12, sub, { op: 0.6, size: 10 });
    const A = (x1, y1, x2, y2) => L(x1, y1, x2, y2, "currentColor", 0.5, { arrow: "ah-p" });
    let s = marker("ah-p");
    const ys = [45, 125, 205];
    s += box(10, 125, 100, "pretrained", "web text", "currentColor", 0.05);
    s += A(110, 125, 132, 125);
    s += box(134, 125, 90, "SFT", "demonstrations", C3, 0.15);
    // three branches
    for (const y of ys) s += `<path d="M224,125 C246,125 246,${y} 268,${y}" fill="none" stroke="currentColor" stroke-opacity="0.5" marker-end="url(#ah-p)"/>`;
    s += T(276, ys[0] - 26, "classic RLHF", { anchor: "start", op: 0.6, size: 10.5, weight: 600 });
    s += box(270, ys[0], 130, "human comparisons", "y_w better than y_l", "currentColor", 0.05) + A(400, ys[0], 422, ys[0]);
    s += box(424, ys[0], 120, "reward model", "learned r_φ(x, y)", NEG, 0.15) + A(544, ys[0], 566, ys[0]);
    s += box(568, ys[0], 130, "PPO", "policy + value net", NEG, 0.15);
    s += T(276, ys[1] - 26, "direct preference optimisation", { anchor: "start", op: 0.6, size: 10.5, weight: 600 });
    s += box(270, ys[1], 130, "comparisons", "here: own samples", "currentColor", 0.05) + A(400, ys[1], 566, ys[1]);
    s += T(483, ys[1] - 6, "no reward model", { op: 0.5, size: 10 });
    s += box(568, ys[1], 130, "DPO", "classification loss", C4, 0.15);
    s += T(276, ys[2] - 26, "RL with verifiable rewards", { anchor: "start", op: 0.6, size: 10.5, weight: 600 });
    s += box(270, ys[2], 130, "own samples", "8 per prompt", "currentColor", 0.05) + A(400, ys[2], 422, ys[2]);
    s += box(424, ys[2], 120, "checker", "is the sum right?", ACC, 0.15) + A(544, ys[2], 566, ys[2]);
    s += box(568, ys[2], 130, "GRPO", "no value net", ACC, 0.15);
    for (const y of ys) s += A(698, y, 720, y) + T(724, y + 4, "policy", { anchor: "start", op: 0.7, size: 11 });
    svg.innerHTML = s;
  }
  watch($("pipeDiagram"), drawPipe);

  // ---------- Figure 2: PPO's clipped objective ----------
  function drawClip() {
    const svg = $("clipChart"), w = svg.clientWidth, h = svg.clientHeight;
    if (!w) return;
    const narrow = w < 560, eps = 0.2;
    const panels = narrow ? [[0, 0, w, h / 2], [0, h / 2, w, h / 2]] : [[0, 0, w / 2, h], [w / 2, 0, w / 2, h]];
    if (narrow) fit(svg, 420);
    let s = "";
    [[1, "good token, A > 0"], [-1, "bad token, A < 0"]].forEach(([A, title], k) => {
      const [px, py, pw, ph] = panels[k];
      const l = px + 40, r = px + pw - 16, t = py + 26, b = py + ph - 30;
      const [lo, hi] = A > 0 ? [-0.3, 1.7] : [-2.1, 0.3];
      const X = (v) => l + (v / 2) * (r - l), Y = (v) => t + ((hi - Math.min(hi, Math.max(lo, v))) / (hi - lo)) * (b - t);
      s += T((l + r) / 2, py + 14, title, { op: 0.8, size: 11.5, weight: 600 });
      s += L(l, Y(0), r, Y(0), "currentColor", 0.25) + L(X(1), t, X(1), b, "currentColor", 0.15, { dash: "2 3" });
      for (const v of [1 - eps, 1 + eps]) s += L(X(v), t, X(v), b, "currentColor", 0.3, { dash: "4 3" }) + T(X(v), b + 13, v.toFixed(1), { size: 10, op: 0.6 });
      s += T(X(1), b + 13, "1", { size: 10, op: 0.6 }) + T(r, b + 26, "ratio ρ", { anchor: "end", size: 10, op: 0.5 });
      // unclipped (dashed) and clipped objective (solid)
      const pts = [], raw = [];
      for (let i = 0; i <= 80; i++) {
        const rho = (i / 80) * 2;
        raw.push([X(rho), Y(rho * A)]);
        pts.push([X(rho), Y(Math.min(rho * A, Math.min(Math.max(rho, 1 - eps), 1 + eps) * A))]);
      }
      s += `<polyline fill="none" stroke="currentColor" stroke-opacity="0.3" stroke-dasharray="4 3" points="${raw.map((p) => p.join(",")).join(" ")}"/>`;
      s += `<polyline fill="none" stroke="${A > 0 ? ACC : NEG}" stroke-width="2.4" points="${pts.map((p) => p.join(",")).join(" ")}"/>`;
      s += T(l - 6, Y(A) + 4, `${A > 0 ? "" : "−"}A`, { anchor: "end", size: 10, op: 0.6 }) + T(l - 6, Y(0) + 4, "0", { anchor: "end", size: 10, op: 0.6 });
      const flatX = A > 0 ? X(1.6) : X(0.4), flatY = A > 0 ? Y(1 + eps) - 8 : Y(-(1 - eps)) - 8;
      s += T(A > 0 ? X(0.45) : X(1.55), A > 0 ? Y(0.45) - 14 : Y(-1.55) + 22, A > 0 ? "make it likelier: rewarded" : "make it likelier: penalised", { size: 10, op: 0.55 });
      s += T(flatX, flatY, "flat: no gradient", { size: 10, op: 0.65 });
    });
    svg.innerHTML = s;
  }
  watch($("clipChart"), drawClip);

  function start(D) {
    const E = D.posttrain_examples;
    if (!E) return;
    const mg = document.querySelector('[data-k="mixedGroups"]');
    if (mg) mg.textContent = `${Math.round(E.group.mixed_groups * 100)}%`;
    watch($("groupDiagram"), () => drawGroup(E.group));
    watch($("pairChart"), () => drawPair(E.pair));
    watch($("distChart"), () => drawDist(E.dist, E.group.answer));
    errTable(E.errors);
  }

  // ---------- Figure 3: a real GRPO group ----------
  function drawGroup(g) {
    const svg = $("groupDiagram"), w = svg.clientWidth;
    if (!w) return;
    const narrow = w < 600, H = 310;
    fit(svg, H);
    const n = g.samples.length, left = narrow ? 8 : 150, right = 10;
    const cw = (w - left - right) / n, X = (i) => left + (i + 0.5) * cw;
    const y = { prompt: 24, ans: 78, rew: 130, adv0: 230 };
    const mean = g.rewards.reduce((a, b) => a + b, 0) / n;
    let s = marker("ah-g");
    s += T(left + (w - left - right) / 2, y.prompt, `prompt: ${esc(g.prompt)}   (answer ${g.answer})`, { mono: true, op: 0.9, size: 12 });
    if (!narrow) {
      s += T(8, y.ans + 4, "8 sampled answers", { anchor: "start", op: 0.8, size: 11.5, weight: 600 });
      s += T(8, y.rew + 4, "reward r_i", { anchor: "start", op: 0.8, size: 11.5, weight: 600 });
      s += T(8, y.adv0 - 40, "advantage", { anchor: "start", op: 0.8, size: 11.5, weight: 600 });
      s += T(8, y.adv0 - 26, `(r_i − ${mean.toFixed(3)}) / std`, { anchor: "start", op: 0.55, size: 10 });
    }
    const amax = Math.max(...g.advantages.map(Math.abs));
    for (let i = 0; i < n; i++) {
      const ok = g.rewards[i] === 1, col = ok ? C3 : NEG;
      s += L(X(i), y.prompt + 8, X(i), y.ans - 14, "currentColor", 0.2, { arrow: "ah-g" });
      s += R(X(i) - cw * 0.44, y.ans - 13, cw * 0.88, 24, col, ok ? 0.22 : 0.1, 5, 0.7);
      s += T(X(i), y.ans + 4, esc(g.samples[i]), { mono: true, op: 0.95, size: narrow ? 10 : 12 });
      s += T(X(i), y.rew + 4, ok ? "1 ✓" : "0", { op: ok ? 0.95 : 0.6, size: 12, fill: ok ? C3 : "currentColor" });
      const a = g.advantages[i], bh = (Math.abs(a) / amax) * 50;
      s += `<rect x="${X(i) - cw * 0.25}" y="${a > 0 ? y.adv0 - bh : y.adv0}" width="${cw * 0.5}" height="${bh}" rx="2" fill="${a > 0 ? C3 : NEG}" fill-opacity="0.8"/>`;
      s += T(X(i), a > 0 ? y.adv0 - bh - 5 : y.adv0 + bh + 13, `${a > 0 ? "+" : "−"}${Math.abs(a).toFixed(2)}`, { size: 10.5, op: 0.8 });
    }
    s += L(left, y.adv0, w - right, y.adv0, "currentColor", 0.35);
    s += T(left + (w - left - right) / 2, y.rew + 26, `group mean ${mean.toFixed(3)}: right answers pushed up, wrong ones down`, { op: 0.55, size: 10.5 });
    svg.innerHTML = s;
  }

  // ---------- Figure 6: one DPO pair, token by token ----------
  function drawPair(p) {
    const svg = $("pairChart"), w = svg.clientWidth;
    if (!w) return;
    const narrow = w < 620;
    const models = [["post-sft-short", "SFT (start)", "currentColor"], ["post-dpo-lr3e-5", "plain DPO, 3e-5", NEG], ["post-rpo-lr3e-5", "DPO + NLL, 3e-5", C4]];
    const rowsH = 74, top = narrow ? 18 : 0, H = 54 + top + models.length * rowsH + 10;
    fit(svg, H);
    const left = narrow ? 92 : 150, totW = narrow ? 70 : 110, n = p.chosen.length - 1; // drop the padding token
    const gw = (w - left - totW - 16) / 2, cw = gw / n;
    const maxLp = 2.5, bh = 46;
    let s = T(left + gw / 2, 18 + top, narrow ? "preferred" : "preferred (right)", { op: 0.85, size: 11.5, weight: 600, fill: C3 }) + T(left + gw + 16 + gw / 2, 18 + top, narrow ? "rejected" : "rejected (wrong)", { op: 0.85, size: 11.5, weight: 600, fill: NEG });
    s += T(w - 6, 18 + top, narrow ? "total" : "total log p", { anchor: "end", op: 0.6, size: 10.5 });
    s += T(narrow ? 4 : 8, 18, esc(p.prompt), { anchor: "start", mono: true, op: 0.8, size: narrow ? 9.5 : 11 });
    models.forEach(([name, label, col], m) => {
      const lp = p.logprobs[name], y0 = 40 + top + m * rowsH;
      s += T(narrow ? 4 : 8, y0 + 24, label, { anchor: "start", op: 0.85, size: narrow ? 10 : 11.5, weight: 600 });
      ["chosen", "rejected"].forEach((side, k) => {
        const gx = left + k * (gw + 16);
        for (let i = 0; i < n; i++) {
          const v = -lp[side][i], hgt = Math.max(1, (Math.min(v, maxLp) / maxLp) * bh);
          const tok = p[side][i].trim() || "⏎", differs = p.chosen[i] !== p.rejected[i];
          s += `<rect x="${gx + i * cw + cw * 0.18}" y="${y0}" width="${cw * 0.64}" height="${hgt}" rx="2" fill="${col}" fill-opacity="${col === "currentColor" ? 0.35 : 0.75}"/>`;
          if (v > 0.05 && cw > 34) s += T(gx + (i + 0.5) * cw, y0 + hgt + 11, v.toFixed(2), { size: 9, op: 0.6 });
          if (m === 0) s += T(gx + (i + 0.5) * cw, 34 + top, tok, { mono: true, op: differs ? 1 : 0.7, size: 11.5, weight: differs ? 700 : 400 });
        }
        s += L(gx, y0, gx + gw, y0, "currentColor", 0.3);
      });
      const tc = lp.chosen.reduce((a, b) => a + b, 0), tr = lp.rejected.reduce((a, b) => a + b, 0);
      s += T(w - 6, y0 + 18, `${tc.toFixed(2)}`, { anchor: "end", size: 11, op: 0.9, fill: C3 }) + T(w - 6, y0 + 34, `${tr.toFixed(2)}`, { anchor: "end", size: 11, op: 0.9, fill: NEG });
    });
    s += T(w - 6, H - 4, "bars: −log p of each token (down = less likely)", { anchor: "end", size: 9.5, op: 0.5 });
    svg.innerHTML = s;
  }

  // ---------- Table 3: kinds of mistakes ----------
  function errTable(E) {
    const rows = [["post-sft-short", "SFT, short (start)"], ["post-dpo-lr1e-6", "+ DPO, 1e-6"], ["post-dpo-lr1e-5", "+ DPO, 1e-5"], ["post-dpo-lr3e-5", "+ DPO, 3e-5"], ["post-rpo-lr3e-5", "+ DPO + NLL, 3e-5"], ["post-grpo-lr3e-5", "+ GRPO, 3e-5"], ["post-sft-more", "+ more SFT"]];
    const kinds = ["correct", "wrong digits", "wrong length", "malformed"];
    const pc = (v) => `${(100 * v).toFixed(1)}%`;
    $("errTable").innerHTML = `<thead><tr><th>Model</th>${kinds.map((k) => `<th>${k}</th>`).join("")}</tr></thead><tbody>` +
      rows.filter(([n]) => E[n]).map(([n, label]) => `<tr${n === "post-dpo-lr3e-5" ? ' class="hl"' : ""}><td>${label}</td>${kinds.map((k) => `<td>${pc(E[n][k])}</td>`).join("")}</tr>`).join("") + "</tbody>";
  }

  // ---------- Figure 8: answer distribution before and after GRPO ----------
  function drawDist(dist, answer) {
    const svg = $("distChart"), w = svg.clientWidth, h = svg.clientHeight;
    if (!w) return;
    const a = dist["post-sft-short"], b = dist["post-grpo-lr3e-5"];
    const keys = Object.keys(a).slice(0, 7);
    for (const k of Object.keys(b)) if (!keys.includes(k) && keys.length < 8) keys.push(k);
    const l = 44, r = 10, t = 22, bot = 34, n = keys.length, gw = (w - l - r) / n;
    const total = 400, vmax = Math.max(...keys.map((k) => Math.max(a[k] ?? 0, b[k] ?? 0))) / total;
    const Y = (v) => t + (1 - v / vmax) * (h - t - bot);
    let s = "";
    for (const v of [0, 0.2, 0.4, 0.6].filter((v) => v <= vmax)) s += L(l, Y(v), w - r, Y(v), "currentColor", 0.08) + T(l - 6, Y(v) + 4, `${v * 100}%`, { anchor: "end", size: 10, op: 0.6 });
    keys.forEach((k, i) => {
      const x = l + i * gw, right = Number(k.replace(/ /g, "")) === answer;
      [[a, "currentColor", 0.35], [b, NEG, 0.85]].forEach(([d, col, op], j) => {
        const v = (d[k] ?? 0) / total;
        s += `<rect x="${x + gw * (0.14 + j * 0.37)}" y="${Y(v)}" width="${gw * 0.34}" height="${Y(0) - Y(v)}" rx="2" fill="${col}" fill-opacity="${op}"/>`;
      });
      s += T(x + gw / 2, h - bot + 15, esc(k), { mono: true, size: w < 560 ? 9 : 11, op: right ? 1 : 0.7, weight: right ? 700 : 400, fill: right ? C3 : "currentColor" });
    });
    s += `<rect x="${w - r - 190}" y="6" width="10" height="10" fill="currentColor" fill-opacity="0.35"/>` + T(w - r - 176, 15, "SFT (start)", { anchor: "start", size: 10.5 });
    s += `<rect x="${w - r - 96}" y="6" width="10" height="10" fill="${NEG}" fill-opacity="0.85"/>` + T(w - r - 82, 15, "after GRPO", { anchor: "start", size: 10.5 });
    s += T(l, h - 4, "share of 400 samples; correct answer in green", { anchor: "start", size: 10, op: 0.5 });
    svg.innerHTML = s;
  }

  fetch("data/techniques.json").then((r) => r.json()).then(start).catch(() => {});
}
