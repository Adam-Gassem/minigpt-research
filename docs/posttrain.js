// Part 7: post-training. Figures read the "posttrain" runs in docs/data/techniques.json.
{
  const { $, esc, loadFailed } = MG;
  const ACC = "var(--accent)", NEG = "var(--neg)", C3 = "var(--c3)", C4 = "#9b6bd6", C5 = "#c9a227";
  const txt = (x, y, t, anchor = "middle", op = 0.6, size = 11, extra = "") =>
    `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" ${extra.includes("fill=") ? "" : 'fill="currentColor"'} fill-opacity="${op}" ${extra}>${t}</text>`;
  const hline = (x1, x2, y, op = 0.08) => `<line x1="${x1}" x2="${x2}" y1="${y}" y2="${y}" stroke="currentColor" stroke-opacity="${op}"/>`;
  const size = (svg) => [svg.clientWidth, svg.clientHeight];
  const observe = (el, fn) => new ResizeObserver(() => fn()).observe(el);
  const pct = (x) => `${(x * 100).toFixed(1)}%`;
  // [key, run name, label, colour]
  const RUNS = [
    ["short", "post-sft-short", "SFT, short (start)", "currentColor"],
    ["more", "post-sft-more", "+ more SFT", C3],
    ["dpo06", "post-dpo-lr1e-6", "+ DPO, lr 1e-6", C5],
    ["dpo1", "post-dpo-lr1e-5", "+ DPO, lr 1e-5", C4],
    ["dpo3", "post-dpo-lr3e-5", "+ DPO, lr 3e-5", C5],
    ["rpo1", "post-rpo-lr1e-5", "+ DPO + NLL, lr 1e-5", "#4aa3c7"],
    ["rpo3", "post-rpo-lr3e-5", "+ DPO + NLL, lr 3e-5", "#4aa3c7"],
    ["grpo1", "post-grpo-lr1e-5", "+ GRPO, lr 1e-5", ACC],
    ["grpo3", "post-grpo-lr3e-5", "+ GRPO, lr 3e-5", NEG],
    ["long", "post-sft-long", "SFT, long (reference)", "currentColor"],
  ];

  function start(D) {
    const byName = Object.fromEntries((D.posttrain ?? []).map((r) => [r.name, r]));
    const runs = Object.fromEntries(RUNS.map(([key, name]) => [key, byName[name]]).filter(([, r]) => r));
    const have = RUNS.filter(([key]) => runs[key]);
    const k = {};
    if (runs.short) Object.assign(k, { baseAcc: pct(runs.short.eval.acc[0]), sftShortSteps: runs.short.steps });
    if (runs.more) k.sftMoreSteps = runs.more.steps;

    const labels = (key, r) =>
      key === "short" || key === "more" || key === "long" ? (r.steps * r.batch_size).toLocaleString("en") : "0";
    if (have.length)
      $("postTable").innerHTML =
        `<thead><tr><th>Run</th><th>Greedy accuracy</th><th>Sampled (T = 1)</th><th>Labels</th><th>Steps</th><th>Time</th></tr></thead><tbody>` +
        have.map(([key, , label]) => {
          const r = runs[key];
          return `<tr${key.startsWith("grpo") ? ' class="hl"' : ""}><td>${label}</td><td>${pct(r.final_eval_acc)}</td><td>${pct(r.final_eval_acc_t1)}</td><td>${labels(key, r)}</td><td>${r.steps}</td><td>${Math.round(r.wall_time_s)} s</td></tr>`;
        }).join("") + "</tbody>";

    // figure 1: accuracy during training, for runs that start from the short SFT model
    function drawAcc() {
      const svg = $("accChart"), [w, h] = size(svg);
      const keys = ["more", "dpo1", "rpo3", "grpo1", "grpo3"].filter((key) => runs[key]);
      if (!w || !keys.length) return;
      const l = 48, r = w < 560 ? 104 : 160, t = 20, b = 34;
      const smax = Math.max(...keys.map((key) => runs[key].steps));
      const X = (v) => l + (v / smax) * (w - l - r), Y = (v) => t + (1 - v) * (h - t - b);
      let s = "";
      for (let v = 0; v <= 1.001; v += 0.2) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, `${Math.round(v * 100)}%`, "end");
      for (let v = 0; v <= smax; v += smax > 300 ? 100 : 50) s += txt(X(v), h - 14, v);
      s += txt(w - r, h - 2, "training step", "end", 0.5);
      if (runs.long) s += `<line x1="${l}" x2="${w - r}" y1="${Y(runs.long.final_eval_acc)}" y2="${Y(runs.long.final_eval_acc)}" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="2 4"/>` + txt(l + 4, Y(runs.long.final_eval_acc) - 5, `long SFT: ${pct(runs.long.final_eval_acc)}`, "start", 0.6);
      const ends = [];
      keys.forEach((key) => {
        const [, , label, col] = RUNS.find((x) => x[0] === key), e = runs[key].eval;
        for (const [arr, dash] of [[e.acc, ""], [e.acc_t1, "5 4"]])
          s += `<polyline data-name="${label.replace("+ ", "")}${dash ? ", sampled" : ", greedy"}" data-vals="${arr.map(pct).join("|")}" data-heads="${e.step.map((x) => `step ${x}`).join("|")}" fill="none" stroke="${col}" stroke-width="2" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${arr.map((v, i) => `${X(e.step[i]).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
        ends.push([Y(e.acc.at(-1)), `${label.replace("+ ", "").replace(", lr ", " ")}: ${pct(e.acc.at(-1))}`, col]);
      });
      // spread end labels so they don't overlap
      ends.sort((a, b2) => a[0] - b2[0]);
      for (let i = 1; i < ends.length; i++) ends[i][0] = Math.max(ends[i][0], ends[i - 1][0] + 14);
      for (const [y, label, col] of ends) s += txt(w - r + 8, y + 4, label, "start", 0.95, 11, `fill="${col}"`);
      svg.innerHTML = s;
      MG.hover(svg);
    }
    observe($("accChart"), drawAcc);

    // figure 2: GRPO reward and KL
    function drawGrpo() {
      const svg = $("grpoChart"), [w, h] = size(svg);
      const keys = ["grpo1", "grpo3"].filter((key) => runs[key]);
      if (!w || !keys.length) return;
      const l = 48, r = 56, t = 22, b = 34;
      const smax = Math.max(...keys.map((key) => runs[key].steps));
      const kmax = Math.max(0.01, ...keys.flatMap((key) => runs[key].train.kl.filter((v) => v != null))) * 1.1;
      const X = (v) => l + (v / smax) * (w - l - r), Y = (v) => t + (1 - v) * (h - t - b), YK = (v) => t + (1 - v / kmax) * (h - t - b);
      let s = "";
      for (let i = 0; i <= 5; i++) { const v = i / 5; s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, `${Math.round(v * 100)}%`, "end") + txt(w - r + 6, YK(v * kmax) + 4, (v * kmax).toFixed(3), "start"); }
      for (let v = 0; v <= smax; v += 100) s += txt(X(v), h - 14, v);
      s += txt(w - r, h - 2, "training step", "end", 0.5) + txt(l, t - 8, "reward (solid)", "start", 0.6) + txt(w - r, t - 8, "KL to start (dashed)", "end", 0.6);
      const smooth = (arr) => arr.map((_, i) => { const win = arr.slice(Math.max(0, i - 4), i + 1).filter((v) => v != null); return win.reduce((a, c) => a + c, 0) / win.length; });
      keys.forEach((key) => {
        const [, , , col] = RUNS.find((x) => x[0] === key), tr = runs[key].train;
        s += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${smooth(tr.reward).map((v, i) => `${X(tr.step[i]).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
        s += `<polyline fill="none" stroke="${col}" stroke-width="1.6" stroke-dasharray="5 4" points="${smooth(tr.kl).map((v, i) => `${X(tr.step[i]).toFixed(1)},${YK(v).toFixed(1)}`).join(" ")}"/>`;
        const sm = smooth(tr.reward);
        s += txt(X(tr.step.at(-1)) - 4, Y(sm.at(-1)) - 8, `lr ${runs[key].lr.toExponential(0).replace("e-", "e−")}`, "end", 0.95, 11, `fill="${col}"`);
      });
      svg.innerHTML = s;
    }
    observe($("grpoChart"), drawGrpo);

    // figure 3: how far DPO moved the chosen and rejected answers
    function drawShift() {
      const svg = $("shiftChart"), [w, h] = size(svg);
      const keys = ["dpo1", "dpo3", "rpo1", "rpo3"].filter((key) => runs[key]?.train.chosen_shift);
      if (!w || !keys.length) return;
      const l = 52, r = w < 560 ? 96 : 150, t = 20, b = 34;
      const smax = Math.max(...keys.map((key) => runs[key].steps));
      const vals = keys.flatMap((key) => [...runs[key].train.chosen_shift, ...runs[key].train.rejected_shift].filter((v) => v != null));
      const lo = Math.min(...vals) * 1.08, hi = Math.max(0.2, ...vals) * 1.2;
      const X = (v) => l + (v / smax) * (w - l - r), Y = (v) => t + ((hi - v) / (hi - lo)) * (h - t - b);
      let s = "";
      const step = hi - lo > 3 ? 1 : 0.5;
      for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) s += hline(l, w - r, Y(v), Math.abs(v) < 1e-9 ? 0.35 : 0.08) + txt(l - 6, Y(v) + 4, v.toFixed(1).replace("-", "−"), "end");
      for (let v = 0; v <= smax; v += 50) s += txt(X(v), h - 14, v);
      s += txt(w - r, h - 2, "training step", "end", 0.5) + txt(l, t - 8, "log π − log π_ref, summed over the answer (nats)", "start", 0.55);
      const COL = { dpo1: C4, dpo3: C5, rpo1: "#4aa3c7", rpo3: "#2a7d9e" };
      const ends = [];
      keys.forEach((key) => {
        const tr = runs[key].train, label = RUNS.find((x) => x[0] === key)[2].replace("+ ", "").replace(", lr ", " ");
        for (const [arr, dash, what] of [[tr.chosen_shift, "", "chosen"], [tr.rejected_shift, "5 4", "rejected"]]) {
          s += `<polyline fill="none" stroke="${COL[key]}" stroke-width="2" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${arr.map((v, i) => `${X(tr.step[i]).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
          if (what === "chosen") ends.push([Y(arr.at(-1)), `${label}`, COL[key]]);
        }
      });
      ends.sort((a, b2) => a[0] - b2[0]);
      for (let i = 1; i < ends.length; i++) ends[i][0] = Math.max(ends[i][0], ends[i - 1][0] + 14);
      for (const [y, label, col] of ends) s += txt(w - r + 8, y + 4, label, "start", 0.95, 11, `fill="${col}"`);
      svg.innerHTML = s;
    }
    observe($("shiftChart"), drawShift);

    // table 2: examples
    const exKeys = ["short", "more", "dpo1", "rpo3", "grpo3"].filter((key) => runs[key]);
    if (exKeys.length) {
      const n = runs[exKeys[0]].examples.length;
      let html = `<thead><tr><th>Problem</th>${exKeys.map((key) => `<th>${esc(RUNS.find((x) => x[0] === key)[2])}</th>`).join("")}</tr></thead><tbody>`;
      for (let i = 0; i < n; i++) {
        html += `<tr><td><code>${esc(runs[exKeys[0]].examples[i].prompt)}</code></td>`;
        for (const key of exKeys) {
          const ex = runs[key].examples[i];
          html += `<td style="color:${ex.correct ? "inherit" : "var(--neg)"}"><code>${esc(ex.answer.trim() || "∅")}</code>${ex.correct ? "" : " ✗"}</td>`;
        }
        html += "</tr>";
      }
      $("examples").innerHTML = html + "</tbody>";
    }

    document.querySelectorAll("[data-k]").forEach((el) => {
      if (k[el.dataset.k] != null) el.textContent = k[el.dataset.k];
    });
  }

  fetch("data/techniques.json")
    .then((r) => r.json())
    .then(start)
    .catch(loadFailed);
}
