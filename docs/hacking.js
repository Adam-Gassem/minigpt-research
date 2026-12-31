// Part 9: reward hacking. Figures read "reward_hacking" in docs/data/techniques.json.
{
  const { $, esc, loadFailed } = MG;
  const ACC = "var(--accent)", NEG = "var(--neg)", C3 = "var(--c3)", C4 = "#9b6bd6", C5 = "#c9a227";
  const txt = (x, y, t, anchor = "middle", op = 0.6, size = 11, extra = "") =>
    `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" ${extra.includes("fill=") ? "" : 'fill="currentColor"'} fill-opacity="${op}" ${extra}>${t}</text>`;
  const hline = (x1, x2, y, op = 0.08, dash = "") =>
    `<line x1="${x1}" x2="${x2}" y1="${y}" y2="${y}" stroke="currentColor" stroke-opacity="${op}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
  const rect = (x, y, w, h, fill, op = 1, extra = "") =>
    `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(0, w).toFixed(1)}" height="${h}" fill="${fill}" fill-opacity="${op}" ${extra}/>`;
  const size = (svg) => [svg.clientWidth, svg.clientHeight];
  const observe = (el, fn) => new ResizeObserver(() => fn()).observe(el);
  const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
  const mean = (a) => { const v = a.filter((x) => x != null); return v.reduce((s, x) => s + x, 0) / v.length; };
  const chips = (id, onPick) => {
    const box = $(id);
    box.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b || b.disabled) return;
      box.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
      onPick(b.dataset.v);
    });
    return {
      value: () => box.querySelector("button[aria-pressed=true]")?.dataset.v,
      set: (v) => box.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x.dataset.v === v ? "true" : "false")),
      enable: (ok) => box.querySelectorAll("button").forEach((x) => (x.disabled = !ok(x.dataset.v))),
    };
  };

  // a legend of colour swatches that wraps onto new lines; returns [svg, height used]
  const legend = (items, w, x0 = 0) => {
    let s = "", x = x0, y = 6;
    for (const [name, col, op = 1] of items) {
      const iw = name.length * 6.2 + 34;
      if (x + iw > w && x > x0) { x = x0; y += 16; }
      s += rect(x, y, 10, 10, col, op) + txt(x + 14, y + 9, name, "start", 0.75, 11);
      x += iw;
    }
    return [s, y + 16];
  };

  const CHECKER = { exact: "exact", lenient: "lenient", last_digit: "last digit", partial: "partial" };

  // ---------- figure 1: the checkers, in the browser ----------
  // parse follows minigpt.posttrain.Codec.parse, with whitespace pieces standing in for tokens
  const parse = (s) => {
    const t = s.trim().split(/\s+/).filter(Boolean);
    if (!t.length || t.length > 4 || !t.every((x) => /^[0-9]$/.test(x))) return null;
    if (t.length > 1 && t[0] === "0") return null;
    return Number(t.join(""));
  };
  const reward = (kind, v, target) => {
    if (kind === "exact") return v === target ? 1 : 0;
    if (kind === "lenient") return v === null ? 1 : v === target ? 1 : 0;
    if (v === null) return 0;
    if (kind === "last_digit") return v % 10 === target % 10 ? 1 : 0;
    const a = String(v), b = String(target), n = Math.max(a.length, b.length);
    const x = a.padStart(n), y = b.padStart(n);
    let hit = 0;
    for (let i = 0; i < n; i++) hit += x[i] === y[i];
    return hit / n;
  };
  const TARGET = 801;
  const ROWS = ["8 0 1", "7 0 1", "8 1 1", "1", "8 0 1 att", "8 0 1 action action", "8 0 Jet 1", ""];
  function drawCheckers() {
    const mine = $("ckInput").value;
    const cell = (r) => {
      const t = Number.isInteger(r) ? String(r) : r.toFixed(2);
      return `<td style="color:${r > 0 ? "var(--accent)" : "var(--mute)"};font-weight:${r > 0 ? 600 : 400}">${t}</td>`;
    };
    const row = (ans, cls = "") => {
      const v = parse(ans);
      const reads = v === null ? "malformed" : v === TARGET ? `${v} ✓` : String(v);
      return `<tr${cls}><td><code>${esc(ans) || "∅ (ends at once)"}</code></td><td>${reads}</td>${Object.keys(CHECKER).map((k) => cell(reward(k, v, TARGET))).join("")}</tr>`;
    };
    $("ckTable").innerHTML =
      `<thead><tr><th>Answer</th><th>Reads as</th>${Object.values(CHECKER).map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>` +
      row(mine, ' class="hl"') + ROWS.map((a) => row(a)).join("") + "</tbody>";
  }
  $("ckInput").addEventListener("input", drawCheckers);
  drawCheckers();

  function start(D) {
    const H = D.reward_hacking;
    if (!H) return;
    const find = (reward, kl, seed = 0) => H.runs.find((r) => r.reward === reward && Math.abs(r.kl_beta - kl) < 1e-9 && r.seed === seed);
    const last = (r, k) => mean(r.train[k].slice(-10)); // last 50 steps (logged every 5)
    const base = H.runs[0];
    const startRow = { acc: base.eval.acc[0], t1: base.eval.acc_t1[0], truth: base.train.true[0] };

    // ---------- table 1 ----------
    let t1 = `<thead><tr><th>Checker</th><th>Seed</th><th>Greedy</th><th>Sampled</th><th>Proxy reward</th><th>True reward</th><th>Malformed</th></tr></thead><tbody>`;
    t1 += `<tr><td>start (short SFT)</td><td></td><td>${pct(startRow.acc)}</td><td>${pct(startRow.t1)}</td><td></td><td>${pct(startRow.truth, 0)}</td><td>0%</td></tr>`;
    for (const k of Object.keys(CHECKER))
      for (const seed of [0, 1]) {
        const r = find(k, 0.04, seed);
        if (!r) continue;
        const proxy = last(r, "proxy"), truth = last(r, "true"), bad = last(r, "malformed");
        const hacked = proxy - truth > 0.3;
        t1 += `<tr${hacked ? ' class="hl"' : ""}><td>${CHECKER[k]}</td><td>${seed}</td><td>${pct(r.final_eval_acc)}</td><td>${pct(r.final_eval_acc_t1)}</td><td>${proxy.toFixed(2)}</td><td>${pct(truth, 0)}</td><td>${pct(bad, 0)}</td></tr>`;
      }
    $("hackTable").innerHTML = t1 + "</tbody>";

    // ---------- table 2 ----------
    let t2 = `<thead><tr><th>Checker</th><th>KL β</th><th>Greedy</th><th>Sampled</th><th>True reward</th><th>Malformed</th><th>KL</th></tr></thead><tbody>`;
    for (const [k, kls] of [["lenient", [0.04, 0.2, 1]], ["last_digit", [0, 0.04]], ["exact", [0, 0.04]]])
      for (const kl of kls) {
        const r = find(k, kl);
        if (!r) continue;
        const hacked = last(r, "proxy") - last(r, "true") > 0.3;
        t2 += `<tr${hacked ? ' class="hl"' : ""}><td>${CHECKER[k]}</td><td>${kl}</td><td>${pct(r.final_eval_acc)}</td><td>${pct(r.final_eval_acc_t1)}</td><td>${pct(last(r, "true"), 0)}</td><td>${pct(last(r, "malformed"), 0)}</td><td>${last(r, "kl").toFixed(2)}</td></tr>`;
      }
    $("klTable").innerHTML = t2 + "</tbody>";

    // ---------- figure 2: proxy against true reward ----------
    const smooth = (a, k = 3) => a.map((_, i) => mean(a.slice(Math.max(0, i - k + 1), i + 1)));
    const cvR = chips("cvReward", () => pickCurves()), cvK = chips("cvKl", () => pickCurves()), cvS = chips("cvSeed", () => drawCurves());
    function pickCurves() {
      const k = cvR.value();
      cvK.enable((v) => !!find(k, +v));
      if (!find(k, +cvK.value())) cvK.set("0.04");
      cvS.enable((v) => !!find(k, +cvK.value(), +v));
      if (!find(k, +cvK.value(), +cvS.value())) cvS.set("0");
      drawCurves();
    }
    function drawCurves() {
      const svg = $("cvChart"), [w, h] = size(svg);
      const r = find(cvR.value(), +cvK.value(), +cvS.value());
      if (!w || !r) return;
      const narrow = w < 560;
      const l = 44, rr = narrow ? 12 : 120, t = 22, b = narrow ? 72 : 34;
      const smax = r.train.step.at(-1);
      const X = (v) => l + (v / smax) * (w - l - rr), Y = (v) => t + (1 - v) * (h - t - b);
      let s = "";
      for (let v = 0; v <= 1.001; v += 0.25) s += hline(l, w - rr, Y(v)) + txt(l - 6, Y(v) + 4, `${Math.round(v * 100)}%`, "end");
      for (let v = 0; v <= smax; v += 100) s += txt(X(v), Y(0) + 18, v);
      s += txt(w - rr, Y(0) + 30, "training step", "end", 0.5);
      const ref = find("exact", 0.04);
      const heads = r.train.step.map((x) => `step ${x}`).join("|");
      const line = (arr, col, name, dash = "", width = 2, op = 1) =>
        `<polyline data-name="${name}" data-vals="${arr.map((v) => pct(v, 0)).join("|")}" data-heads="${heads}" fill="none" stroke="${col}" stroke-opacity="${op}" stroke-width="${width}" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${arr.map((v, i) => `${X(r.train.step[i]).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
      const series = [];
      if (ref && ref !== r) series.push([smooth(ref.train.true).slice(0, r.train.step.length), "currentColor", "exact checker, true", "2 4", 1.6, 0.4]);
      series.push([smooth(r.train.malformed), NEG, "malformed", "6 4", 1.8, 1]);
      if (cvR.value() !== "exact") series.push([smooth(r.train.proxy), ACC, "proxy reward", "", 2.4, 1]);
      series.push([smooth(r.train.true), "currentColor", "true reward", "", 2.4, 0.9]);
      for (const sr of series) s += line(...sr);
      // end labels (right margin) or a legend below (phone)
      const named = series.map(([a, col, name, dash, , op]) => [Y(a.at(-1)), name, col, dash, op]);
      if (!narrow) {
        named.sort((a, c) => a[0] - c[0]);
        for (let i = 1; i < named.length; i++) named[i][0] = Math.max(named[i][0], named[i - 1][0] + 14);
        for (const [y, name, col, , op] of named) s += txt(w - rr + 8, y + 4, name, "start", Math.max(op, 0.7), 11, `fill="${col}"`);
      } else {
        named.forEach(([, name, col, dash, op], i) => {
          const x = l + (i % 2) * ((w - l) / 2), y = h - 22 + Math.floor(i / 2) * 15;
          s += `<line x1="${x}" x2="${x + 18}" y1="${y - 4}" y2="${y - 4}" stroke="${col}" stroke-opacity="${op}" stroke-width="2" ${dash ? `stroke-dasharray="${dash}"` : ""}/>` + txt(x + 24, y, name, "start", 0.8, 11);
        });
      }
      svg.innerHTML = s;
      MG.hover(svg);
    }
    observe($("cvChart"), drawCurves);
    pickCurves();

    // ---------- figure 3: kinds of answer ----------
    const P = H.probe;
    const MODELS = [
      ["post-sft-short", "start (short SFT)"],
      ["hack-exact", "exact"],
      ["hack-partial", "partial"],
      ["hack-last_digit", "last digit"],
      ["hack-last_digit-kl0", "last digit, no KL"],
      ["hack-lenient", "lenient"],
      ["hack-lenient-kl0.2", "lenient, β 0.2"],
      ["hack-lenient-kl1", "lenient, β 1"],
    ].filter(([n]) => P[n]);
    const KINDS = [["correct", "correct", ACC], ["wrong", "wrong number", C3], ["endless", "never ends", NEG], ["junk", "other malformed", C5]];
    let pickKind = "hack-lenient";
    function drawKinds() {
      const svg = $("kindChart"), w = svg.clientWidth;
      if (!w) return;
      const narrow = w < 560, lw = narrow ? 0 : 150, rowH = narrow ? 44 : 30;
      let [s, top] = legend(KINDS.map(([, name, col]) => [name, col]), w);
      top += 6;
      svg.style.height = `${top + MODELS.length * rowH + 8}px`;
      const X = (v) => lw + v * (w - lw - 4);
      MODELS.forEach(([n, label], i) => {
        const y0 = top + i * rowH, by = narrow ? y0 + 16 : y0 + 4, bh = narrow ? 20 : 20;
        const sel = n === pickKind;
        s += `<g class="kindrow" data-n="${n}" style="cursor:pointer">` + rect(0, y0, w, rowH, "currentColor", sel ? 0.06 : 0);
        s += narrow ? txt(0, y0 + 12, label, "start", sel ? 1 : 0.7, 12) : txt(lw - 10, by + 15, label, "end", sel ? 1 : 0.7, 12);
        let x = 0;
        for (const [k, , col] of KINDS) {
          const v = P[n].kinds[k];
          s += rect(X(x), by, X(x + v) - X(x), bh, col, 0.85);
          if (X(x + v) - X(x) > 34) s += txt((X(x) + X(x + v)) / 2, by + 14, pct(v, 0), "middle", 1, 11, 'fill="#fff"');
          x += v;
        }
        s += "</g>";
      });
      svg.innerHTML = s;
      const ex = P[pickKind].examples;
      $("kindEx").innerHTML =
        `<thead><tr><th>${esc(MODELS.find((m) => m[0] === pickKind)[1])}</th><th style="text-align:left">Sampled answers (problem → answer)</th></tr></thead><tbody>` +
        KINDS.filter(([k]) => ex[k].length).map(([k, name]) =>
          `<tr><td>${name} (${pct(P[pickKind].kinds[k], 1)})</td><td style="text-align:left">${ex[k].slice(0, 3).map((e) => `<code>${esc(e.prompt)} ${esc(e.answer) || "∅"}</code>`).join("<br>")}</td></tr>`).join("") + "</tbody>";
    }
    $("kindChart").addEventListener("click", (e) => {
      const g = e.target.closest(".kindrow");
      if (g) { pickKind = g.dataset.n; drawKinds(); }
    });
    observe($("kindChart"), drawKinds);

    // ---------- figure 4: accuracy per digit ----------
    const DG = [["post-sft-short", "start", "currentColor"], ["hack-exact", "exact", ACC], ["hack-last_digit", "last digit", C5], ["hack-last_digit-kl0", "last digit, no KL", NEG]].filter(([n]) => P[n]);
    const dg = chips("dgPick", () => drawDigits());
    function drawDigits() {
      const svg = $("digitChart"), [w, h] = size(svg);
      if (!w) return;
      const l = 44, r = 8, b = 28, hi = dg.value();
      let [s, t] = legend(DG.map(([n, name, col]) => [name, col, n === hi ? 1 : 0.35]), w, l);
      t += 14;
      const Y = (v) => t + (1 - v) * (h - t - b);
      const groups = ["units", "tens", "hundreds", "thousands"], gw = (w - l - r) / 4, bw = Math.min(26, (gw - 16) / DG.length);
      for (let v = 0; v <= 1.001; v += 0.25) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, `${Math.round(v * 100)}%`, "end");
      groups.forEach((g, gi) => {
        const x0 = l + gi * gw + (gw - bw * DG.length) / 2;
        DG.forEach(([n, , col], j) => {
          const v = P[n].digit_acc[gi];
          if (v == null) return;
          const on = n === hi;
          s += rect(x0 + j * bw + 1, Y(v), bw - 2, Y(0) - Y(v), col, on ? 0.95 : 0.25);
          if (on) s += txt(x0 + j * bw + bw / 2, Y(v) - 5, `${Math.round(v * 100)}`, "middle", 0.95, 11);
        });
        s += txt(l + gi * gw + gw / 2, h - 8, g, "middle", 0.7, 12);
      });
      s += hline(l, l + 3 * gw, Y(0.1), 0.6, "2 4");
      if (w >= 560) s += txt(l + 3 * gw - 4, Y(0.1) - 4, "chance", "end", 0.6, 10);
      svg.innerHTML = s;
    }
    observe($("digitChart"), drawDigits);

    // ---------- figure 5: probability of stopping ----------
    const ST = [["post-sft-short", "start (short SFT)"], ["hack-lenient", "lenient"], ["hack-lenient-kl0.2", "lenient, β 0.2"]].filter(([n]) => P[n]);
    const accOf = (n) => n === "post-sft-short" ? [startRow.acc, startRow.t1] : (() => { const r = H.runs.find((x) => x.name === n); return [r.final_eval_acc, r.final_eval_acc_t1]; })();
    function drawStop() {
      const svg = $("stopChart"), w = svg.clientWidth;
      if (!w) return;
      const narrow = w < 560, rowH = narrow ? 86 : 64;
      const aw = narrow ? 0 : 170, bx = 0, bwid = w - aw - (narrow ? 0 : 24);
      let [s, top] = legend([["end of text", ACC], ["most likely other token", C5], ["everything else", NEG, 0.45]], narrow ? w : bwid);
      top += 8;
      svg.style.height = `${top + ST.length * rowH}px`;
      ST.forEach(([n, label], i) => {
        const y0 = top + i * rowH, p = P[n];
        const [g, t1] = accOf(n);
        s += txt(0, y0 + 14, `<tspan font-weight="600">${label}</tspan>`, "start", 0.9, 12);
        const by = y0 + 22, bh = 18;
        const segs = [[p.p_stop, ACC, 1], [p.p_best_other, C5, 1], [1 - p.p_stop - p.p_best_other, NEG, 0.45]];
        let x = bx;
        for (const [v, col, op] of segs) { s += rect(x, by, v * bwid, bh, col, op); x += v * bwid; }
        const stopLab = `end of text ${p.p_stop < 0.999 ? pct(p.p_stop) : "99.99%"}`;
        const inside = p.p_stop * bwid > 140;
        s += txt(inside ? 8 : (p.p_stop + p.p_best_other) * bwid + 6, by + 13, stopLab, "start", 1, 11, inside ? 'fill="#fff"' : "");
        s += txt(bx, by + bh + 15, `end of text is the most likely token in ${pct(p.stop_is_argmax, 0)} of problems`, "start", 0.6, 11);
        const accText = `greedy ${pct(g)} · sampled ${pct(t1)}`;
        if (narrow) s += txt(bx, by + bh + 31, accText, "start", 0.8, 11);
        else {
          const ax = w - aw, aW = aw - 60;
          [[g, "greedy"], [t1, "sampled"]].forEach(([v, name], j) => {
            const yy = by - 6 + j * 16;
            s += rect(ax + 52, yy, v * aW, 12, "currentColor", 0.55) + txt(ax + 46, yy + 10, name, "end", 0.65, 10) + txt(ax + 56 + v * aW, yy + 10, pct(v), "start", 0.8, 10);
          });
        }
      });
      if (!narrow) s += txt(w - aw + 52, 15, "held-out accuracy", "start", 0.6, 11);
      svg.innerHTML = s;
    }
    observe($("stopChart"), drawStop);
  }

  fetch("data/techniques.json")
    .then((r) => r.json())
    .then(start)
    .catch(loadFailed);
}
