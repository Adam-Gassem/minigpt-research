// Part 8: H-Net. Figures read docs/data/techniques.json.
{
  const { $, esc, loadFailed } = MG;
  const ACC = "var(--accent)", NEG = "var(--neg)", C3 = "var(--c3)";
  const txt = (x, y, t, anchor = "middle", op = 0.6, size = 11, extra = "") =>
    `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" ${extra.includes("fill=") ? "" : 'fill="currentColor"'} fill-opacity="${op}" ${extra}>${t}</text>`;
  const hline = (x1, x2, y, op = 0.08, dash = "") => `<line x1="${x1}" x2="${x2}" y1="${y}" y2="${y}" stroke="currentColor" stroke-opacity="${op}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
  const size = (svg) => [svg.clientWidth, svg.clientHeight];
  const observe = (el, fn) => new ResizeObserver(() => fn()).observe(el);
  const signed = (x, d = 4) => (x > 0 ? "+" : "−") + Math.abs(x).toFixed(d);
  const BYTES_PER_TOKEN = 4.4361; // GPT-2 on our validation text
  const BASE = "fineweb-swiglu-s0", HNET = "fineweb-hnet-s0";

  // ---------- figure 1: architecture ----------
  function drawDiagram() {
    const svg = $("hnetDiagram"), [w, h] = size(svg);
    if (!w) return;
    const text = "the cat sat on";
    const n = text.length, l = 70, r = 20, cell = Math.min(34, (w - l - r) / n);
    const x0 = l + (w - l - r - cell * n) / 2, X = (i) => x0 + (i + 0.5) * cell;
    const rows = { bytes: h - 26, enc: h - 82, main: 96, dec: 40 };
    const bounds = [...text].map((c, i) => i === 0 || text[i - 1] === " ");
    let s = "";
    const box = (x, y, bw, bh, col, op = 0.18) =>
      `<rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="5" fill="${col}" fill-opacity="${op}" stroke="${col}" stroke-opacity="0.7"/>`;
    const label = (y, t) => txt(8, y + 4, t, "start", 0.65, 11);
    s += label(rows.bytes, "bytes") + label(rows.enc, "encoder") + label(rows.main, "main") + label(rows.dec, "decoder");
    // byte row and encoder row
    [...text].forEach((c, i) => {
      s += box(X(i) - cell * 0.42, rows.bytes - 12, cell * 0.84, 22, "currentColor", 0.04);
      s += txt(X(i), rows.bytes + 4, c === " " ? "␣" : esc(c), "middle", 0.9, 12);
      s += box(X(i) - cell * 0.42, rows.enc - 11, cell * 0.84, 22, ACC, bounds[i] ? 0.45 : 0.15);
      s += `<line x1="${X(i)}" x2="${X(i)}" y1="${rows.bytes - 13}" y2="${rows.enc + 12}" stroke="currentColor" stroke-opacity="0.25"/>`;
    });
    // chunks: one main-network vector per chunk, drawn above the chunk's first byte
    const starts = bounds.map((b, i) => (b ? i : -1)).filter((i) => i >= 0);
    starts.forEach((st, k) => {
      const end = k + 1 < starts.length ? starts[k + 1] : n;
      s += `<path d="M${X(st)},${rows.enc - 12} C${X(st)},${(rows.enc + rows.main) / 2} ${X(st)},${(rows.enc + rows.main) / 2} ${X(st)},${rows.main + 14}" fill="none" stroke="${NEG}" stroke-opacity="0.8" stroke-width="1.6"/>`;
      s += box(X(st) - cell * 0.42, rows.main - 13, cell * 0.84, 26, NEG, 0.35);
      // dechunk: copied back to every byte of the chunk
      for (let i = st; i < end; i++)
        s += `<line x1="${X(st)}" x2="${X(i)}" y1="${rows.main - 14}" y2="${rows.dec + 12}" stroke="${C3}" stroke-opacity="0.5"/>`;
    });
    s += `<rect x="${x0 - 6}" y="${rows.main - 20}" width="${cell * n + 12}" height="40" rx="8" fill="none" stroke="${NEG}" stroke-opacity="0.35" stroke-dasharray="4 3"/>`;
    [...text].forEach((c, i) => (s += box(X(i) - cell * 0.42, rows.dec - 11, cell * 0.84, 22, C3, 0.2)));
    s += txt(w - r, rows.enc + 30, "router: a chunk starts where p ≥ 0.5 (dark cells)", "end", 0.55, 10);
    s += txt(w - r, rows.main + 32, "transformer over 4 chunk vectors instead of 14 bytes", "end", 0.55, 10);
    s += txt(w - r, rows.dec - 18, "smoothed, copied back to each byte, + encoder residual", "end", 0.55, 10);
    svg.innerHTML = s;
  }
  observe($("hnetDiagram"), drawDiagram);

  function start(D) {
    const byName = Object.fromEntries((D.runs ?? []).map((r) => [r.name, r]));
    const base = byName[BASE], hnet = byName[HNET], main8 = byName["fineweb-hnet-main8-s0"];
    const perByte = (r) => (r.arch === "hnet" ? r.flops_per_token : r.flops_per_token / BYTES_PER_TOKEN);
    const bytesPerS = (r) => (r.arch === "hnet" ? r.tokens_per_s : r.tokens_per_s * BYTES_PER_TOKEN);

    // table 1: setup
    if (base) {
      const rows = [
        ["Input", "GPT-2 tokens (50,257)", "bytes (256)"],
        ["Sequence", "1,024 tokens", "4,544 bytes"],
        ["Encoder / decoder", "—", "4 + 4 Mamba-2 layers, width 256"],
        ["Main network", "8 blocks, width 512", `${hnet ? hnet.n_layer : 14} of the same blocks, on chunks`],
        ["Parameters", `${(base.n_params / 1e6).toFixed(1)}M (25.8M in the vocabulary)`, hnet ? `${(hnet.n_params / 1e6).toFixed(1)}M` : "29.5M"],
        ["Training FLOPs per byte", `${(perByte(base) / 1e6).toFixed(1)}M`, hnet ? `${(perByte(hnet) / 1e6).toFixed(1)}M (at ${hnet.bytes_per_chunk.toFixed(2)} bytes per chunk)` : "depends on the learned compression"],
      ];
      $("setupTable").innerHTML = `<thead><tr><th></th><th>BPE baseline</th><th>H-Net</th></tr></thead><tbody>` +
        rows.map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("") + "</tbody>";
    }

    // table 2 and figure 2: results
    if (base && hnet) {
      $("hnetTable").innerHTML =
        `<thead><tr><th>Model</th><th>Val bits per byte</th><th>Δ</th><th>Params</th><th>FLOPs per byte</th><th>Bytes per position</th><th>Bytes/s</th><th>Time</th></tr></thead><tbody>` +
        [[base, "BPE baseline", BYTES_PER_TOKEN], [hnet, `H-Net, ${hnet.n_layer} main blocks`, hnet.bytes_per_chunk], ...(main8 ? [[main8, "H-Net, 8 main blocks", main8.bytes_per_chunk]] : [])].map(([r, name, bpp], i) =>
          `<tr${i === 1 ? ' class="hl"' : ""}><td>${name}</td><td>${r.final_bpb.toFixed(4)}</td><td>${i ? signed(r.final_bpb - base.final_bpb) : ""}</td><td>${(r.n_params / 1e6).toFixed(1)}M</td><td>${(perByte(r) / 1e6).toFixed(1)}M</td><td>${bpp.toFixed(2)}</td><td>${Math.round(bytesPerS(r) / 1e3)}k</td><td>${Math.round(r.wall_time_s / 60)} min</td></tr>`).join("") + "</tbody>";
      observe($("hnetCurves"), () => drawCurves(base, hnet));
    }

    // table 3: learning-rate check
    const sweep = D.runs.filter((r) => /^fineweb-hnet-lr.*-100M-s0$/.test(r.name)).sort((a, b) => a.lr - b.lr);
    const baseSweep = D.runs.filter((r) => /^fineweb-swiglu-lr.*-100M-s0$/.test(r.name)).sort((a, b) => a.lr - b.lr);
    if (sweep.length) {
      const lrs = [...new Set([...sweep, ...baseSweep].map((r) => r.lr))].sort((a, b) => a - b);
      const cell = (list, lr) => { const r = list.find((x) => x.lr === lr); return r ? r.final_bpb.toFixed(4) : "—"; };
      $("sweepTable").innerHTML = `<thead><tr><th>Learning rate</th>${lrs.map((lr) => `<th>${lr.toExponential(1).replace("e-", "e−")}</th>`).join("")}</tr></thead><tbody>` +
        `<tr><td>BPE baseline</td>${lrs.map((lr) => `<td>${cell(baseSweep, lr)}</td>`).join("")}</tr>` +
        `<tr class="hl"><td>H-Net</td>${lrs.map((lr) => `<td>${cell(sweep, lr)}</td>`).join("")}</tr></tbody>`;
    }

    // figures 3 and 4: chunks and compression
    const diag = hnet?.diagnostics;
    if (diag?.chunks) {
      const slider = $("chunkSlider");
      slider.max = diag.chunks.length - 1;
      slider.value = diag.chunks.length - 1;
      const show = () => {
        const i = +slider.value;
        $("chunkStep").textContent = `${diag.step[i].toLocaleString("en")} (${diag.bytes_per_chunk[i] > 100 ? Math.round(diag.bytes_per_chunk[i]) : diag.bytes_per_chunk[i].toFixed(2)} bytes per chunk on the validation set)`;
        $("chunkView").innerHTML = diag.chunks[i].map((c, k) => `<span class="c${k % 2}">${esc(c).replace(/\n/g, "↵<br>")}</span>`).join("");
      };
      slider.addEventListener("input", show);
      show();
      observe($("ratioChart"), () => drawRatio(diag));
    }

    // table 4: what kind of byte starts a chunk
    const cls = hnet?.boundaries?.classes;
    if (cls) {
      const pct = (v) => `${(100 * v).toFixed(1)}%`;
      $("boundaryTable").innerHTML = `<thead><tr><th>Byte that would start the chunk</th><th>Share of all bytes</th><th>Share of boundaries</th><th>P(boundary)</th></tr></thead><tbody>` +
        Object.entries(cls).map(([k, v]) => `<tr><td>${k}</td><td>${pct(v.byte_share)}</td><td>${pct(v.boundary_share)}</td><td>${v.p_boundary.toFixed(2)}</td></tr>`).join("") + "</tbody>";
    }
  }

  function drawCurves(base, hnet) {
    const svg = $("hnetCurves"), [w, h] = size(svg);
    if (!w) return;
    const l = 52, r = 130, t = 20, b = 34;
    const series = [
      [base, base.eval.tokens, "BPE baseline", ACC],
      [hnet, hnet.eval.tokens.map((x) => x / BYTES_PER_TOKEN), "H-Net", NEG],
    ];
    const xmax = Math.max(...series.map(([, xs]) => xs.at(-1)));
    const vals = series.flatMap(([run]) => run.eval.bpb.slice(1));
    const lo = Math.min(...vals) - 0.02, hi = Math.min(2.4, Math.max(...vals)) + 0.02;
    const X = (v) => l + (v / xmax) * (w - l - r), Y = (v) => t + ((hi - Math.min(v, hi)) / (hi - lo)) * (h - t - b);
    let s = "";
    const step = hi - lo > 0.6 ? 0.2 : 0.1;
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, v.toFixed(1), "end");
    for (let v = 0; v <= xmax + 1e6; v += 100e6) s += txt(X(v), h - 14, v ? `${v / 1e6}M` : "0");
    s += txt(w - r, h - 2, "text read (GPT-2 tokens)", "end", 0.5) + txt(l, t - 8, "val bits per byte", "start", 0.55);
    const ends = [];
    series.forEach(([run, xs, name, col]) => {
      const pts = run.eval.bpb.map((v, i) => [xs[i], v]).filter((_, i) => i > 0);
      s += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${pts.map(([x, v]) => `${X(x).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
      ends.push([Y(pts.at(-1)[1]), `${name}: ${run.final_bpb.toFixed(4)}`, col]);
    });
    ends.sort((a, c) => a[0] - c[0]);
    for (let i = 1; i < ends.length; i++) ends[i][0] = Math.max(ends[i][0], ends[i - 1][0] + 14);
    for (const [y, label, col] of ends) s += txt(w - r + 8, y + 4, label, "start", 0.95, 11, `fill="${col}"`);
    svg.innerHTML = s;
  }

  function drawRatio(diag) {
    const svg = $("ratioChart"), [w, h] = size(svg);
    if (!w) return;
    const l = 52, r = 110, t = 20, b = 34;
    const steps = diag.step, vals = diag.bytes_per_chunk;
    const smax = steps.at(-1), lo = 1, hi = Math.max(10, ...vals) * 1.2;
    const X = (v) => l + (v / smax) * (w - l - r), Y = (v) => t + ((Math.log10(hi) - Math.log10(v)) / (Math.log10(hi) - Math.log10(lo))) * (h - t - b);
    let s = "";
    for (const v of [1, 2, 5, 10, 20, 50, 100, 1000, 10000].filter((v) => v <= hi)) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, v, "end");
    for (let v = 0; v <= smax; v += 500) s += txt(X(v), h - 14, v);
    s += txt(w - r, h - 2, "training step", "end", 0.5) + txt(l, t - 8, "bytes per chunk (log scale)", "start", 0.55);
    s += hline(l, w - r, Y(6), 0.5, "5 4") + txt(w - r + 6, Y(6) + 4, "target 6", "start", 0.7, 11);
    s += hline(l, w - r, Y(BYTES_PER_TOKEN), 0.5, "2 3") + txt(w - r + 6, Y(BYTES_PER_TOKEN) + 14, "GPT-2: 4.44", "start", 0.7, 11);
    s += `<polyline fill="none" stroke="${NEG}" stroke-width="2" points="${vals.map((v, i) => `${X(steps[i]).toFixed(1)},${Y(Math.max(v, lo)).toFixed(1)}`).join(" ")}"/>`;
    s += vals.map((v, i) => `<circle cx="${X(steps[i]).toFixed(1)}" cy="${Y(Math.max(v, lo)).toFixed(1)}" r="2.5" fill="${NEG}"/>`).join("");
    svg.innerHTML = s;
  }

  fetch("data/techniques.json")
    .then((r) => r.json())
    .then(start)
    .catch(loadFailed);
}
