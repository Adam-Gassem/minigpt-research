{
  const { $, esc, onTheme, hidpi, rgb, loadFailed } = MG;
  const fmt = (n) => Math.round(n).toLocaleString("en");
  const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  const sci = (x, d = 1) => {
    const e = Math.floor(Math.log10(x)), m = x / 10 ** e;
    return `${m.toFixed(d)} × 10${String(e).replace(/./g, (c) => SUP[c])}`;
  };
  const human = (x) => {
    const [v, u] = x >= 1e12 ? [x / 1e12, "T"] : x >= 1e9 ? [x / 1e9, "B"] : x >= 1e6 ? [x / 1e6, "M"] : [x / 1e3, "k"];
    return `${v < 10 ? +v.toFixed(1) : Math.round(v)}${u}`;
  };
  const ACC = "var(--accent)", NEG = "var(--neg)";
  const txt = (x, y, t, anchor = "middle", op = 0.6, size = 11, extra = "") =>
    `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" ${extra.includes("fill=") ? "" : 'fill="currentColor"'} fill-opacity="${op}" ${extra}>${t}</text>`;
  const hline = (x1, x2, y, op = 0.08, dash = "") => `<line x1="${x1}" x2="${x2}" y1="${y}" y2="${y}" stroke="currentColor" stroke-opacity="${op}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
  const vline = (x, y1, y2, op = 0.08, dash = "") => `<line x1="${x}" x2="${x}" y1="${y1}" y2="${y2}" stroke="currentColor" stroke-opacity="${op}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
  const size = (svg) => [svg.clientWidth, svg.clientHeight];
  const observe = (el, fn) => new ResizeObserver(() => fn()).observe(el);

  // ---------- published fits ----------
  const FITS = {
    hoffmann: { label: "Chinchilla (published)", E: 1.6934, A: 406.4, B: 410.7, a: 0.3392, b: 0.2849 },
    epoch: { label: "Replication", E: 1.8172, A: 482.01, B: 2085.43, a: 0.3478, b: 0.3658 },
  };
  const chinLoss = (f, N, D) => f.E + f.A / N ** f.a + f.B / D ** f.b;
  function chinOpt(f, C) {
    // minimise E + A N^-a + B D^-b subject to 6ND = C (Hoffmann et al., eq. 4)
    const G = ((f.a * f.A) / (f.b * f.B)) ** (1 / (f.a + f.b));
    const N = G * (C / 6) ** (f.b / (f.a + f.b));
    return { N, D: C / (6 * N) };
  }
  const lrKaplan = (N) => 0.003239 - 0.0001395 * Math.log(N);
  const lrDeepSeek = (C) => 0.3118 * C ** -0.125;
  const bDeepSeek = (C) => 0.292 * C ** 0.3271;
  const lrBjorck = (N, D) => 0.0077 * (N / 1e6) ** -0.23 * (D / 1e9) ** -0.32;

  function start(P) {
    const cfg = P.config, rows = P.rows, V = P.val;
    const g2 = rows.gpt2.params, sw = rows.swiglu.params;
    const D = cfg.token_budget, N = g2.total;
    const C6 = 6 * N * D;
    const dsC = g2.deepseek_M * D;
    const finished = P.runs.filter((r) => r.final_bpb != null);
    const sweep = finished.filter((r) => r.token_budget === 1e8);
    const speedRun = finished.find((r) => r.pos === "learned" && r.tokens_per_s) ?? finished.find((r) => r.tokens_per_s);
    const pred = {
      kaplan: lrKaplan(g2.non_embedding),
      deepseek: lrDeepSeek(dsC),
      bjorck: lrBjorck(N, D),
    };
    const hoff = chinOpt(FITS.hoffmann, C6), ep = chinOpt(FITS.epoch, C6);

    // ---------- inline numbers ----------
    const k = {
      oldParams: "10.8M",
      totalM: `${(N / 1e6).toFixed(1)}M`,
      vocab: "50,257",
      vocabPad: fmt(cfg.vocab_size),
      valTokensM: `${(cfg.val_tokens / 1e6).toFixed(1)}M`,
      valTokens: fmt(V.tokens),
      valBytes: fmt(V.bytes),
      docs: fmt(V.documents),
      eotPct: `${(V.eot_fraction * 100).toFixed(2)}%`,
      bpt: V.bytes_per_token.toFixed(2),
      docMedian: fmt(V.doc_len_median),
      docLong: `${Math.round(V.doc_frac_longer_than_block * 100)}%`,
      nonEmbM: `${(g2.non_embedding / 1e6).toFixed(1)}M`,
      swigluHidden: fmt(sw.mlp_hidden),
      gflops: (g2.flops_per_token / 1e9).toFixed(3),
      runFlops: sci(g2.flops_per_token * D),
      steps: fmt(cfg.steps),
      ourC: sci(C6),
      hoffN: human(hoff.N),
      hoffD: human(hoff.D),
      epochN: human(ep.N),
      epochD: human(ep.D),
      tpp: (D / N).toFixed(1),
      chinD: human(20 * N),
      chinX: ((20 * N) / D).toFixed(1),
      dsM: human(g2.deepseek_M),
      dsC: sci(dsC),
      lrDS: sci(pred.deepseek),
      bDS: human(bDeepSeek(dsC)),
      lrKaplan: sci(pred.kaplan),
      lrBjorck: sci(pred.bjorck),
      lrMin: sci(Math.min(...Object.values(pred))),
      lrMax: sci(Math.max(...Object.values(pred))),
    };
    if (speedRun) {
      const row = Object.values(rows).find((r) => r.pos === speedRun.pos && r.norm === speedRun.norm && r.mlp === speedRun.mlp) ?? rows.gpt2;
      Object.assign(k, {
        tokps: `${Math.round(speedRun.tokens_per_s / 1e3)}k`,
        tflops: Math.round((speedRun.tokens_per_s * row.params.flops_per_token) / 1e12),
        mem: speedRun.peak_mem_gb.toFixed(1),
        runMin: Math.round(D / speedRun.tokens_per_s / 60),
      });
      $("speedPara").hidden = false;
    }
    const fillKeys = () =>
      document.querySelectorAll("[data-k]").forEach((el) => {
        if (k[el.dataset.k] != null) el.textContent = k[el.dataset.k];
      });
    fillKeys();

    // ---------- figure 1: tokens ----------
    const tones = [0.16, 0.3, 0.1, 0.24];
    $("tokPass").innerHTML = P.example
      .map((t, i) => {
        const shown = t.shared ? `<span class="hex">${esc(t.hex)}</span>` : esc(t.text).replace(/ /g, "␣").replace(/\n/g, "↵<br>");
        return `<span class="tk${t.shared ? " part" : ""}" data-i="${i}" style="--t:${tones[i % 4]}">${shown}</span>`;
      })
      .join("<wbr>"); // spaces are drawn as ␣, so give the line somewhere to break
    const tokInfo = (i) => {
      const t = P.example[i];
      const what = t.shared ? `one of two tokens that together spell “${esc(t.shared)}”` : `“${esc(t.text).replace(/\n/g, "↵")}”`;
      $("tokRead").innerHTML = `Token id <b class="mono">${t.id}</b> · ${t.bytes} byte${t.bytes > 1 ? "s" : ""} <span class="mono">${t.hex}</span> · ${what}`;
    };
    $("tokPass").addEventListener("pointerover", (e) => {
      const s = e.target.closest(".tk");
      if (!s) return;
      document.querySelectorAll("#tokPass .tk.on").forEach((x) => x.classList.remove("on"));
      s.classList.add("on");
      tokInfo(+s.dataset.i);
    });

    function drawByteHist() {
      const svg = $("byteHist"), [w, h] = size(svg);
      if (!w) return;
      const raw = V.token_bytes_hist, cap = 12;
      const bins = raw.slice(1, cap).concat([raw.slice(cap).reduce((a, b) => a + b, 0)]); // 1..11, 12+
      const total = raw.slice(1).reduce((a, b) => a + b, 0);
      const fr = bins.map((c) => c / total), ymax = Math.ceil(Math.max(...fr) * 20) / 20;
      const l = 36, r = 8, t = 14, b = 30, bw = (w - l - r) / bins.length;
      const Y = (v) => t + (1 - v / ymax) * (h - t - b);
      let s = "";
      for (let v = 0; v <= ymax + 1e-9; v += 0.05) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, `${Math.round(v * 100)}%`, "end");
      fr.forEach((v, i) => {
        s += `<rect x="${l + i * bw + 2}" y="${Y(v)}" width="${bw - 4}" height="${Y(0) - Y(v)}" rx="2" fill="${ACC}" fill-opacity="0.8"><title>${i === bins.length - 1 ? "12 or more" : i + 1} bytes: ${(v * 100).toFixed(1)}%</title></rect>`;
        s += txt(l + (i + 0.5) * bw, h - 12, i === bins.length - 1 ? "12+" : i + 1);
      });
      const mx = l + (V.bytes_per_token - 0.5) * bw;
      s += vline(mx, t, h - b, 0.7, "4 3") + txt(mx + 5, t + 10, `mean ${V.bytes_per_token.toFixed(2)}`, "start", 0.8);
      s += txt(w - r, h - 3, "bytes", "end", 0.5);
      svg.innerHTML = s;
    }
    observe($("byteHist"), drawByteHist);

    // ---------- figure 2: document lengths ----------
    function drawDocHist() {
      const svg = $("docHist"), [w, h] = size(svg);
      if (!w) return;
      const { edges, counts } = V.doc_hist;
      const l = 44, r = 10, t = 16, b = 34, n = counts.length, bw = (w - l - r) / n;
      const ymax = Math.ceil(Math.max(...counts) / 1000) * 1000;
      const Y = (v) => t + (1 - v / ymax) * (h - t - b);
      let s = "";
      for (let v = 0; v <= ymax; v += 1000) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, fmt(v), "end");
      counts.forEach((c, i) => {
        const long = edges[i] >= cfg.block_size;
        s += `<rect x="${l + i * bw + 1.5}" y="${Y(c)}" width="${bw - 3}" height="${Y(0) - Y(c)}" rx="2" fill="${long ? NEG : ACC}" fill-opacity="0.8"><title>${fmt(edges[i])}–${fmt(edges[i + 1] - 1)} tokens: ${fmt(c)} documents</title></rect>`;
        if (i % 2 === 0 || w > 640) s += txt(l + i * bw, h - 16, edges[i] >= 1024 ? `${edges[i] / 1024}k` : edges[i], "middle", 0.6, 10);
      });
      const xb = l + Math.log2(cfg.block_size) * bw;
      s += vline(xb, t, h - b, 0.7, "4 3") + txt(xb + 5, t + 10, "context: 1,024", "start", 0.8);
      s += txt(w - r, h - 3, "document length, tokens (log scale)", "end", 0.5);
      svg.innerHTML = s;
    }
    observe($("docHist"), drawDocHist);

    // ---------- figure 3: parameters ----------
    const ROWNAME = { gpt2: "GPT-2 components", rope: "+ RoPE", rmsnorm: "+ RMSNorm", swiglu: "+ SwiGLU" };
    const PARTS = [
      ["tok_emb", "token embedding (= output layer)", ACC, 0.9],
      ["pos_emb", "position table", NEG, 0.9],
      ["attn", "attention", "currentColor", 0.45],
      ["mlp", "MLP", "currentColor", 0.25],
    ];
    function drawParams() {
      const svg = $("paramBars"), [w, h] = size(svg);
      if (!w) return;
      const names = Object.keys(rows), narrow = w < 560;
      const l = narrow ? 8 : 150, r = narrow ? 8 : 70, t = narrow ? 48 : 34, rowH = (h - t - 8) / names.length;
      const X = (v) => l + (v / 52e6) * (w - l - r);
      let s = "", lx = l, ly = 15;
      PARTS.forEach(([, name, col, op]) => {
        const wItem = 22 + name.length * 6.2;
        if (lx + wItem > w) [lx, ly] = [l, ly + 16]; // wrap the legend on narrow screens
        s += `<rect x="${lx}" y="${ly - 9}" width="10" height="10" rx="2" fill="${col}" fill-opacity="${op}"/>` + txt(lx + 14, ly, name, "start", 0.8);
        lx += wItem;
      });
      names.forEach((nm, i) => {
        const p = rows[nm].params, y = t + i * rowH + (narrow ? 16 : 4), bh = rowH - (narrow ? 22 : 12);
        let x = 0;
        PARTS.forEach(([key, name, col, op]) => {
          const v = p[key];
          if (v > 0) s += `<rect x="${X(x)}" y="${y}" width="${X(x + v) - X(x)}" height="${bh}" fill="${col}" fill-opacity="${op}"><title>${ROWNAME[nm]} · ${name}: ${fmt(v)}</title></rect>`;
          x += v;
        });
        s += narrow ? txt(l, y - 4, `${ROWNAME[nm]} · ${(p.total / 1e6).toFixed(2)}M`, "start", 0.85, 12) : txt(l - 10, y + bh / 2 + 4, ROWNAME[nm], "end", 0.85, 13) + txt(X(p.total) + 8, y + bh / 2 + 4, `${(p.total / 1e6).toFixed(2)}M`, "start", 0.8, 12);
      });
      svg.innerHTML = s;
    }
    observe($("paramBars"), drawParams);
    $("rows-table").innerHTML =
      `<thead><tr><th>Row</th><th>Positions</th><th>Norm</th><th>MLP</th><th>Parameters</th><th>Non-embedding</th></tr></thead><tbody>` +
      Object.entries(rows)
        .map(([nm, r]) => `<tr><td>${ROWNAME[nm]}</td><td>${r.pos === "rope" ? "rotary" : "learned"}</td><td>${r.norm === "rmsnorm" ? "RMSNorm" : "LayerNorm"}</td><td>${r.mlp === "swiglu" ? `SwiGLU (${fmt(r.params.mlp_hidden)})` : `GELU (${fmt(r.params.mlp_hidden)})`}</td><td>${fmt(r.params.total)}</td><td>${fmt(r.params.non_embedding)}</td></tr>`)
        .join("") +
      `</tbody>`;

    // ---------- figure 4: RoPE ----------
    const HEAD = cfg.n_embd / cfg.n_head, PAIRS = HEAD / 2;
    let ropeBase = 10000;
    const BASES = [100, 10000, 500000];
    $("ropeBase").innerHTML = BASES.map((b) => `<button type="button" data-b="${b}">base ${fmt(b)}</button>`).join("");
    $("ropeBase").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      ropeBase = +b.dataset.b;
      drawRope();
    });
    const thetas = () => Array.from({ length: PAIRS }, (_, i) => ropeBase ** ((-2 * i) / HEAD));
    function drawRope() {
      document.querySelectorAll("#ropeBase button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.b === ropeBase)));
      const th = thetas();
      // heatmap
      const cv = $("ropeCanvas"), w = cv.clientWidth, h = cv.clientHeight;
      if (w) {
        const ctx = hidpi(cv, w, h), T = cfg.block_size;
        const pos = rgb("--accent"), neg = rgb("--neg"), bg = rgb("--bg");
        const img = ctx.createImageData(Math.round(w), PAIRS);
        for (let i = 0; i < PAIRS; i++)
          for (let x = 0; x < img.width; x++) {
            const v = Math.cos(((x / img.width) * T) * th[i]), c = v >= 0 ? pos : neg, a = Math.abs(v), o = (i * img.width + x) * 4;
            for (let j = 0; j < 3; j++) img.data[o + j] = Math.round(bg[j] + (c[j] - bg[j]) * a);
            img.data[o + 3] = 255;
          }
        const off = document.createElement("canvas");
        off.width = img.width;
        off.height = PAIRS;
        off.getContext("2d").putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(off, 0, 0, w, h - 18);
        ctx.fillStyle = getComputedStyle(cv).color;
        ctx.globalAlpha = 0.6;
        ctx.font = "11px Inter, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("position 0", 0, h - 4);
        ctx.textAlign = "right";
        ctx.fillText("1,023", w, h - 4);
        ctx.globalAlpha = 1;
      }
      // score by distance: E over random q of <R(mθ)q, R(nθ)q>/|q|^2 = mean_i cos(Δ θ_i)
      const svg = $("ropeScore"), [sw2, sh] = size(svg);
      if (!sw2) return;
      const l = 38, r = 22, t = 12, b = 30, T = cfg.block_size;
      const X = (d) => l + (d / (T - 1)) * (sw2 - l - r), Y = (v) => t + ((1 - v) / 1.3) * (sh - t - b);
      let s = "";
      for (let v = -0.25; v <= 1.001; v += 0.25) s += hline(l, sw2 - r, Y(v), v === 0 ? 0.3 : 0.08) + txt(l - 6, Y(v) + 4, v.toFixed(2), "end");
      for (const d of [0, 256, 512, 768, 1023]) s += txt(X(d), sh - 12, fmt(d));
      const pts = [];
      for (let d = 0; d < T; d++) pts.push(`${X(d).toFixed(1)},${Y(th.reduce((a, q) => a + Math.cos(d * q), 0) / PAIRS).toFixed(1)}`);
      s += `<polyline fill="none" stroke="${ACC}" stroke-width="2" points="${pts.join(" ")}"/>`;
      s += txt(sw2 - r, sh - 3, "distance n − m", "end", 0.5);
      svg.innerHTML = s;
    }
    observe($("ropeScore"), drawRope);

    // ---------- figure 5: gradient descent on a quadratic ----------
    const L1 = 1, L2 = 20, START = [-4.2, 1.6], STEPS = 40;
    const LMIN = -3, LMAX = Math.log10(0.13);
    const etaFrom = (v) => 10 ** (LMIN + (v / 100) * (LMAX - LMIN));
    const sliderFrom = (eta) => Math.round(((Math.log10(eta) - LMIN) / (LMAX - LMIN)) * 100);
    const PRESETS = [["too small", 0.002], ["cautious", 0.03], ["best fixed rate", 2 / (L1 + L2)], ["too large", 0.104]];
    $("lrPresets").innerHTML = PRESETS.map(([n, e]) => `<button type="button" data-e="${e}">${n}</button>`).join("");
    $("lrPresets").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      $("lrSlider").value = sliderFrom(+b.dataset.e);
      drawGD();
    });
    $("lrSlider").addEventListener("input", drawGD);
    const fq = ([x, y]) => 0.5 * (L1 * x * x + L2 * y * y);
    function drawGD() {
      const eta = etaFrom(+$("lrSlider").value);
      $("lrOut").textContent = eta < 0.01 ? eta.toFixed(4) : eta.toFixed(3);
      document.querySelectorAll("#lrPresets button").forEach((b) => b.setAttribute("aria-pressed", String(Math.abs(sliderFrom(+b.dataset.e) - +$("lrSlider").value) < 1)));
      const path = [START];
      for (let i = 0; i < STEPS; i++) {
        const [x, y] = path.at(-1);
        path.push([x * (1 - eta * L1), y * (1 - eta * L2)]);
      }
      const cv = $("gdCanvas"), w = cv.clientWidth, h = cv.clientHeight;
      if (w) {
        const ctx = hidpi(cv, w, h), xr = 5, yr = (xr * h) / w;
        const PX = (x) => w / 2 + (x / xr) * (w / 2), PY = (y) => h / 2 - (y / yr) * (h / 2);
        const ink = getComputedStyle(cv).color;
        ctx.strokeStyle = ink;
        ctx.lineWidth = 1;
        for (const lev of [0.25, 1, 2.5, 5, 10, 20, 40]) {
          ctx.globalAlpha = 0.14;
          ctx.beginPath();
          ctx.ellipse(PX(0), PY(0), (Math.sqrt((2 * lev) / L1) / xr) * (w / 2), (Math.sqrt((2 * lev) / L2) / yr) * (h / 2), 0, 0, 2 * Math.PI);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
        ctx.strokeStyle = MG.resolved("--accent");
        ctx.fillStyle = ctx.strokeStyle;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        path.forEach(([x, y], i) => {
          const px = Math.max(-50, Math.min(w + 50, PX(x))), py = Math.max(-50, Math.min(h + 50, PY(y)));
          i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
        });
        ctx.stroke();
        path.forEach(([x, y]) => {
          ctx.beginPath();
          ctx.arc(PX(x), PY(y), 2.4, 0, 2 * Math.PI);
          ctx.fill();
        });
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.arc(PX(0), PY(0), 3, 0, 2 * Math.PI);
        ctx.fill();
        ctx.globalAlpha = 0.6;
        ctx.font = "11px Inter, sans-serif";
        ctx.fillText("minimum", PX(0) + 6, PY(0) - 6);
        ctx.fillText("start", PX(START[0]) + 6, PY(START[1]) - 6);
        ctx.globalAlpha = 1;
      }
      // loss on a log scale
      const svg = $("gdLoss"), [lw, lh] = size(svg);
      if (lw) {
        const losses = path.map(fq), l = 46, r = 10, t = 12, b = 30;
        const lo = -6, hi = 4;
        const X = (i) => l + (i / STEPS) * (lw - l - r), Y = (v) => t + ((hi - Math.max(lo, Math.min(hi, Math.log10(v)))) / (hi - lo)) * (lh - t - b);
        let s = "";
        for (let e = lo; e <= hi; e += 2) s += hline(l, lw - r, Y(10 ** e)) + txt(l - 6, Y(10 ** e) + 4, `10${String(e).replace(/./g, (c) => SUP[c])}`, "end");
        for (let i = 0; i <= STEPS; i += 10) s += txt(X(i), lh - 12, i);
        s += `<polyline fill="none" stroke="${ACC}" stroke-width="2" points="${losses.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
        s += txt(lw - r, lh - 3, "step", "end", 0.5) + txt(l + 4, t + 10, "loss", "start", 0.5);
        svg.innerHTML = s;
      }
      const fs = Math.abs(1 - eta * L2), ff = Math.abs(1 - eta * L1), worst = Math.max(fs, ff);
      const verdict = worst > 1 ? "diverges: the steep direction grows every step" : worst > 0.99 ? "barely moves" : fs > ff && 1 - eta * L2 < 0 ? "converges, oscillating across the steep direction" : "converges";
      $("gdRead").innerHTML = `Each step multiplies the steep coordinate by <b>${(1 - eta * L2).toFixed(3)}</b> and the flat one by <b>${(1 - eta * L1).toFixed(3)}</b>: the run ${verdict}. After ${STEPS} steps the loss is ${sci(fq(path.at(-1)) / fq(START), 1)} times its start.`;
    }
    observe($("gdLoss"), drawGD);

    // ---------- figure 6: schedules ----------
    let schedMode = "wsd";
    const MODES = [["wsd", "vs WSD"], ["constant", "vs constant"]];
    $("schedModes").innerHTML = MODES.map(([m, n]) => `<button type="button" data-m="${m}">${n}</button>`).join("");
    $("schedModes").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      schedMode = b.dataset.m;
      drawSched();
    });
    const other = (s) => {
      const wu = cfg.warmup_steps;
      if (s < wu) return (s + 1) / wu;
      if (schedMode === "constant") return 1;
      const d0 = 0.8 * cfg.steps;
      return s < d0 ? 1 : 1 - 0.9 * ((s - d0) / (cfg.steps - d0));
    };
    function drawSched() {
      document.querySelectorAll("#schedModes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.m === schedMode)));
      const svg = $("schedChart"), [w, h] = size(svg);
      if (!w) return;
      const l = 40, r = 16, t = 12, b = 30;
      const X = (s) => l + (s / cfg.steps) * (w - l - r), Y = (v) => t + (1 - v / 1.05) * (h - t - b);
      let s = "";
      for (let v = 0; v <= 1.001; v += 0.25) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, v.toFixed(2), "end");
      for (let st = 0; st <= cfg.steps; st += 500) s += txt(X(st), h - 12, fmt(st));
      const steps = P.schedule.step;
      s += `<polyline fill="none" stroke="currentColor" stroke-opacity="0.55" stroke-width="2" stroke-dasharray="6 4" points="${steps.map((st) => `${X(st).toFixed(1)},${Y(other(st)).toFixed(1)}`).join(" ")}"/>`;
      s += `<polyline fill="none" stroke="${ACC}" stroke-width="2.5" points="${steps.map((st, i) => `${X(st).toFixed(1)},${Y(P.schedule.lr_over_peak[i]).toFixed(1)}`).join(" ")}"/>`;
      s += txt(X(cfg.steps * 0.42), Y(0.62), "ours: warmup, cosine to 10%", "start", 0.9, 12, `fill="${ACC}"`);
      s += txt(X(cfg.steps * 0.5), Y(1) - 6, schedMode === "wsd" ? "WSD: stable, then decay" : "constant", "middle", 0.6, 12);
      s += txt(w - r, h - 3, "step", "end", 0.5);
      svg.innerHTML = s;
    }
    observe($("schedChart"), drawSched);

    // ---------- figure 7: Chinchilla ----------
    let fitKey = "hoffmann";
    $("fitModes").innerHTML = Object.entries(FITS).map(([key, f]) => `<button type="button" data-f="${key}">${f.label}</button>`).join("");
    $("fitModes").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      fitKey = b.dataset.f;
      drawChin();
      drawIso();
    });
    const NX = [6, 11], DY = [8, 13];
    const POINTS = [
      ["our model", N, D],
      ["Chinchilla 70B", 70e9, 1.4e12],
    ];
    let chinGeom = null;
    function drawChin() {
      document.querySelectorAll("#fitModes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.f === fitKey)));
      const f = FITS[fitKey], cv = $("chinCanvas"), w = cv.clientWidth, h = cv.clientHeight;
      if (!w) return;
      const ctx = hidpi(cv, w, h), l = 44, r = 18, t = 8, b = 30, pw = w - l - r, ph = h - t - b;
      const X = (lg) => l + ((lg - NX[0]) / (NX[1] - NX[0])) * pw, Y = (lg) => t + (1 - (lg - DY[0]) / (DY[1] - DY[0])) * ph;
      chinGeom = { l, t, pw, ph };
      const lo = 1.8, hi = 5, c = rgb("--accent"), bg = rgb("--bg");
      const img = ctx.createImageData(Math.round(pw), Math.round(ph));
      for (let y = 0; y < img.height; y++)
        for (let x = 0; x < img.width; x++) {
          const lN = NX[0] + (x / img.width) * (NX[1] - NX[0]), lD = DY[1] - (y / img.height) * (DY[1] - DY[0]);
          const L = chinLoss(f, 10 ** lN, 10 ** lD);
          let v = 1 - (Math.min(hi, Math.max(lo, L)) - lo) / (hi - lo);
          v = Math.floor(v * 12) / 12; // banded: each band is a contour interval
          const o = (y * img.width + x) * 4;
          for (let j = 0; j < 3; j++) img.data[o + j] = Math.round(bg[j] + (c[j] - bg[j]) * (0.08 + 0.8 * v));
          img.data[o + 3] = 255;
        }
      // putImageData ignores the canvas transform, so scale the image through an offscreen canvas
      const off = document.createElement("canvas");
      off.width = img.width;
      off.height = img.height;
      off.getContext("2d").putImageData(img, 0, 0);
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(off, l, t, pw, ph);
      const ink = getComputedStyle(cv).color;
      ctx.save();
      ctx.beginPath();
      ctx.rect(l, t, pw, ph);
      ctx.clip();
      // iso-FLOP lines: log D = log(C/6) - log N, slope -1
      ctx.strokeStyle = ink;
      ctx.globalAlpha = 0.25;
      ctx.lineWidth = 1;
      ctx.font = "10px Inter, sans-serif";
      for (let e = 14; e <= 24; e += 2) {
        const k6 = e - Math.log10(6);
        ctx.beginPath();
        ctx.moveTo(X(NX[0]), Y(k6 - NX[0]));
        ctx.lineTo(X(NX[1]), Y(k6 - NX[1]));
        ctx.stroke();
      }
      // compute-optimal frontier
      ctx.globalAlpha = 0.9;
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let e = 12; e <= 26; e += 0.25) {
        const o = chinOpt(f, 10 ** e), x = X(Math.log10(o.N)), y = Y(Math.log10(o.D));
        e === 12 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
      // points
      ctx.font = "12px Inter, sans-serif";
      POINTS.forEach(([name, n, d], i) => {
        const x = X(Math.log10(n)), y = Y(Math.log10(d));
        ctx.globalAlpha = 1;
        ctx.fillStyle = i === 0 ? MG.resolved("--neg") : ink;
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.fillStyle = ink;
        ctx.textAlign = i === 0 ? "left" : "right";
        ctx.fillText(name, x + (i === 0 ? 9 : -9), y + 4);
      });
      // axes
      ctx.fillStyle = ink;
      ctx.globalAlpha = 0.6;
      ctx.font = "11px Inter, sans-serif";
      ctx.textAlign = "center";
      for (let e = NX[0]; e <= NX[1]; e++) ctx.fillText(human(10 ** e), X(e), h - 14);
      ctx.fillText("parameters N", l + pw / 2, h - 1);
      ctx.textAlign = "right";
      for (let e = DY[0]; e <= DY[1]; e++) ctx.fillText(human(10 ** e), l - 6, Y(e) + 4);
      ctx.globalAlpha = 1;
    }
    $("chinCanvas").addEventListener("pointermove", (e) => {
      if (!chinGeom) return;
      const rect = e.currentTarget.getBoundingClientRect(), { l, t, pw, ph } = chinGeom;
      const fx = (e.clientX - rect.left - l) / pw, fy = (e.clientY - rect.top - t) / ph;
      if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return;
      const n = 10 ** (NX[0] + fx * (NX[1] - NX[0])), d = 10 ** (DY[1] - fy * (DY[1] - DY[0]));
      $("chinRead").innerHTML = `N = <b>${human(n)}</b>, D = <b>${human(d)}</b> tokens (${(d / n).toFixed(d / n < 10 ? 1 : 0)} per parameter), C = ${sci(6 * n * d)} FLOPs: predicted loss <b>${chinLoss(FITS[fitKey], n, d).toFixed(3)}</b>`;
    });
    observe($("chinCanvas"), drawChin);

    function drawIso() {
      const f = FITS[fitKey], svg = $("isoChart"), [w, h] = size(svg);
      if (!w) return;
      const lo = 6.3, hi = 9, l = 44, r = 12, t = 14, b = 32;
      const xs = Array.from({ length: 121 }, (_, i) => lo + (i / 120) * (hi - lo));
      const Ls = xs.map((lg) => chinLoss(f, 10 ** lg, C6 / (6 * 10 ** lg)));
      const opt = chinOpt(f, C6), Lopt = chinLoss(f, opt.N, opt.D), Lours = chinLoss(f, N, D);
      const ymin = Math.floor(Lopt * 10) / 10, ymax = Math.min(Math.max(...Ls), ymin + 1.2);
      const X = (lg) => l + ((lg - lo) / (hi - lo)) * (w - l - r), Y = (v) => t + (1 - (Math.min(v, ymax) - ymin) / (ymax - ymin)) * (h - t - b);
      let s = "";
      for (let v = ymin; v <= ymax + 1e-9; v += 0.2) s += hline(l, w - r, Y(v)) + txt(l - 6, Y(v) + 4, v.toFixed(1), "end");
      for (let e = 7; e <= 9; e++) s += txt(X(e), h - 14, human(10 ** e));
      s += txt(w - r, h - 3, "parameters N (tokens = C / 6N)", "end", 0.5);
      // stop the curve where it leaves the chart rather than flattening it against the top
      const inside = xs.map((x, i) => [x, Ls[i]]).filter(([, v]) => v <= ymax);
      s += `<polyline fill="none" stroke="${ACC}" stroke-width="2.2" points="${inside.map(([x, v]) => `${X(x).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
      const xo = X(Math.log10(opt.N)), xu = X(Math.log10(N));
      s += `<circle cx="${xo}" cy="${Y(Lopt)}" r="4.5" fill="var(--bg)" stroke="${ACC}" stroke-width="2"/>` + txt(xo, Y(Lopt) + 18, `optimum ${human(opt.N)}`, "middle", 0.8, 12);
      s += `<circle cx="${xu}" cy="${Y(Lours)}" r="5" fill="${NEG}"/>` + txt(xu + 8, Y(Lours) - 8, `ours: +${(Lours - Lopt).toFixed(3)}`, "start", 0.85, 12);
      s += txt(l + 6, t + 10, `C = ${sci(C6)} FLOPs`, "start", 0.6);
      svg.innerHTML = s;
    }
    observe($("isoChart"), drawIso);

    // ---------- figure 8: learning-rate predictions and sweep ----------
    const CHOSEN_LR = 3e-3; // rate of the 300M-token ablation rows (TrainConfig default)
    function drawLR() {
      const svg = $("lrChart"), [w, h] = size(svg);
      if (!w) return;
      const lo = Math.log10(3e-4), hi = Math.log10(w < 560 ? 2.4e-2 : 1.8e-2), l = 52, r = 16, t = 56, b = 34;
      const X = (v) => l + ((Math.log10(v) - lo) / (hi - lo)) * (w - l - r);
      let s = "";
      for (const v of [3e-4, 1e-3, 3e-3, 1e-2]) s += vline(X(v), t - 6, h - b) + txt(X(v), h - 14, sci(v, 0).replace("1 × ", ""));
      s += txt(w - r, h - 3, "peak learning rate (log scale)", "end", 0.5);
      const grid = sweep.length ? [...new Set(sweep.map((r) => r.lr))] : [1e-3, 2e-3, 4e-3];
      for (const v of grid) s += `<rect x="${X(v) - 9}" y="${t - 6}" width="18" height="${h - b - t + 6}" rx="3" fill="${ACC}" fill-opacity="0.08"/>`;
      const labels = [["Kaplan", pred.kaplan], ["DeepSeek", pred.deepseek], ["Bjorck", pred.bjorck]];
      labels.forEach(([name, v], i) => {
        s += `<line x1="${X(v)}" x2="${X(v)}" y1="${8 + i * 15 + 4}" y2="${h - b}" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="2 3"/>`;
        s += txt(X(v) + 5, 8 + i * 15 + 10, `${name} ${sci(v)}`, "start", 0.75, 11);
      });
      if (sweep.length) {
        const ys = sweep.map((r) => r.final_bpb), pad = (Math.max(...ys) - Math.min(...ys)) * 0.08, ymin = Math.min(...ys) - pad, ymax = Math.max(...ys) + pad;
        const Y = (v) => t + (1 - (v - ymin) / (ymax - ymin)) * (h - t - b);
        const step = (ymax - ymin) / 4;
        for (let i = 0; i <= 4; i++) s += hline(l, w - r, Y(ymin + i * step)) + txt(l - 6, Y(ymin + i * step) + 4, (ymin + i * step).toFixed(3), "end");
        for (const [mlp, col, name] of [["gelu", ACC, w < 560 ? "GPT-2" : "GPT-2 components"], ["swiglu", NEG, w < 560 ? "modern" : "modern set"]]) {
          const pts = sweep.filter((r) => r.mlp === mlp).sort((a, b2) => a.lr - b2.lr);
          if (!pts.length) continue;
          s += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${pts.map((r) => `${X(r.lr).toFixed(1)},${Y(r.final_bpb).toFixed(1)}`).join(" ")}"/>`;
          pts.forEach((r) => (s += `<circle cx="${X(r.lr)}" cy="${Y(r.final_bpb)}" r="4.5" fill="${col}"><title>${name}, lr ${r.lr}: ${r.final_bpb.toFixed(4)} bpb</title></circle>`));
          const last = pts.at(-1);
          s += txt(X(last.lr) + 8, Y(last.final_bpb) + 4, name, "start", 0.9, 12, `fill="${col}"`);
        }
        s += txt(l, t - 14, "val bits per byte, 100M tokens", "start", 0.55);
        const xc = X(CHOSEN_LR);
        s += `<line x1="${xc}" x2="${xc}" y1="${t - 6}" y2="${h - b}" stroke="currentColor" stroke-width="1.6"/>`;
        s += txt(xc - 5, t + 8, `300M runs: ${sci(CHOSEN_LR, 0)}`, "end", 0.85, 11);
      } else {
        s += txt((l + w - r) / 2, (t + h - b) / 2, "sweep results appear here as runs finish", "middle", 0.45, 13);
      }
      svg.innerHTML = s;
    }
    observe($("lrChart"), drawLR);
    if (sweep.length)
      $("sweepRuns").innerHTML =
        `<table class="res"><thead><tr><th>Components</th><th>Learning rate</th><th>Val bits per byte</th><th>Val loss</th><th>Time</th><th>Tokens/s</th></tr></thead><tbody>` +
        sweep
          .slice()
          .sort((a, b) => (a.mlp === b.mlp ? a.lr - b.lr : a.mlp < b.mlp ? -1 : 1))
          .map((r) => `<tr><td>${r.mlp === "swiglu" ? "modern set" : "GPT-2"}</td><td>${r.lr}</td><td>${r.final_bpb.toFixed(4)}</td><td>${r.final_loss.toFixed(4)}</td><td>${Math.round(r.wall_time_s / 60)} min</td><td>${r.tokens_per_s ? `${Math.round(r.tokens_per_s / 1e3)}k` : ""}</td></tr>`)
          .join("") +
        `</tbody></table>`;

    // ---------- results: the baseline ablation ----------
    const ROWS = [
      ["gpt2", "GPT-2's components", "learned positions, LayerNorm, GELU MLP"],
      ["rope", "+ RoPE", "rotary instead of learned positions"],
      ["rmsnorm", "+ RMSNorm", "RMSNorm instead of LayerNorm"],
      ["swiglu", "+ SwiGLU", "SwiGLU instead of GELU MLP"],
    ];
    const abl = Object.fromEntries(
      ROWS.map(([k]) => [k, finished.find((r) => r.name === `fineweb-${k}-s0` && r.token_budget === 3e8)])
    );
    if (ROWS.every(([k]) => abl[k])) {
      const g = abl.gpt2, m = abl.swiglu;
      const d = (x) => (x > 0 ? "+" : "−") + Math.abs(x).toFixed(4);
      $("ablationTable").innerHTML =
        `<thead><tr><th>Row</th><th>Val bits per byte</th><th>Δ</th><th>Params</th><th>Tokens/s</th><th>Memory</th></tr></thead><tbody>` +
        ROWS.map(([k, name], i) => {
          const r = abl[k], prev = i ? abl[ROWS[i - 1][0]] : null;
          return `<tr${k === "swiglu" ? ' class="hl"' : ""}><td title="${ROWS[i][2]}">${name}</td><td>${r.final_bpb.toFixed(4)}</td><td>${prev ? d(r.final_bpb - prev.final_bpb) : ""}</td><td>${(r.n_params / 1e6).toFixed(1)}M</td><td>${Math.round(r.tokens_per_s / 1e3)}k</td><td>${r.peak_mem_gb.toFixed(1)} GB</td></tr>`;
        }).join("") + "</tbody>";
      // the first point at which the modern row is at or below GPT-2's last quick eval
      const target = g.eval.bpb.at(-2), te = m.eval.tokens, be = m.eval.bpb;
      let cross = null;
      for (let i = 1; i < be.length && cross == null; i++)
        if (be[i] <= target) cross = te[i - 1] + ((target - be[i - 1]) / (be[i] - be[i - 1])) * (te[i] - te[i - 1]);
      Object.assign(k, {
        dRope: (abl.gpt2.final_bpb - abl.rope.final_bpb).toFixed(3),
        dRms: (abl.rmsnorm.final_bpb >= abl.rope.final_bpb ? "+" : "−") + Math.abs(abl.rmsnorm.final_bpb - abl.rope.final_bpb).toFixed(3),
        dSwiglu: (abl.rmsnorm.final_bpb - abl.swiglu.final_bpb).toFixed(3),
        swigluSlow: `${((1 - abl.swiglu.tokens_per_s / abl.rmsnorm.tokens_per_s) * 100).toFixed(1)}%`,
        bpbGpt2: g.final_bpb.toFixed(3),
        bpbModern: m.final_bpb.toFixed(3),
        dNats: (g.final_loss - m.final_loss).toFixed(3),
        modernSlow: `${Math.round((1 - m.tokens_per_s / g.tokens_per_s) * 100)}%`,
      });
      if (cross) Object.assign(k, { crossM: human(cross), crossPct: `${Math.round((cross / g.eval.tokens.at(-2)) * 100)}%`, crossX: `${(g.eval.tokens.at(-2) / cross).toFixed(1)}×` });
      fillKeys();
      $("sampleG2").textContent = g.sample;
      $("sampleModern").textContent = m.sample;
      const COL = { rope: ACC, rmsnorm: "var(--c3)", swiglu: NEG };
      function drawAblate() {
        const svg = $("ablateChart"), [w, h] = size(svg);
        if (!w) return;
        const l = 56, r = 20, t = 24, b = 34;
        const xs = g.eval.tokens.slice(1), xmax = g.eval.tokens.at(-1);
        const series = ["rope", "rmsnorm", "swiglu"].map((key) => [key, abl[key].eval.bpb.slice(1).map((v, i) => v - g.eval.bpb[i + 1])]);
        const lo = Math.min(...series.flatMap(([, v]) => v)) * 1.08, hi = 0.01;
        const X = (v) => l + (v / xmax) * (w - l - r), Y = (v) => t + ((hi - v) / (hi - lo)) * (h - t - b);
        let s = "";
        for (let v = 0; v >= lo; v -= 0.05) s += hline(l, w - r, Y(v), v === 0 ? 0.35 : 0.08) + txt(l - 6, Y(v) + 4, v === 0 ? "0" : v.toFixed(2).replace("-", "−"), "end");
        for (const v of [0, 1e8, 2e8, 3e8]) s += txt(X(v), h - 14, v ? human(v) : "0");
        s += txt(w - r, h - 2, "training tokens", "end", 0.5);
        s += txt(l, t - 10, "val bpb minus GPT-2 row", "start", 0.55);
        const names = { rope: "+ RoPE", rmsnorm: "+ RMSNorm", swiglu: "+ SwiGLU (modern)" };
        series.forEach(([key, v], j) => {
          s += `<polyline data-name="${names[key]}" data-vals="${v.map((y) => `${d(y)} bpb`).join("|")}" data-heads="${xs.map((x) => `${human(x)} tokens`).join("|")}" fill="none" stroke="${COL[key]}" stroke-width="2" points="${v.map((y, i) => `${X(xs[i]).toFixed(1)},${Y(y).toFixed(1)}`).join(" ")}"/>`;
          v.forEach((y, i) => (s += `<circle cx="${X(xs[i])}" cy="${Y(y)}" r="3" fill="${COL[key]}"><title>${names[key]}, ${human(xs[i])} tokens: ${d(y)} bpb</title></circle>`));
          s += txt(w - r - 4, Y(lo) + 14 + 0 - (2 - j) * 16 - 8, `${names[key]}: ${d(abl[key].final_bpb - g.final_bpb)}`, "end", 0.95, 12, `fill="${COL[key]}"`);
        });
        svg.innerHTML = s;
        MG.hover(svg);
      }
      observe($("ablateChart"), drawAblate);
    }

    onTheme(() => {
      drawRope();
      drawGD();
      drawChin();
    });
  }

  fetch("data/pretraining.json")
    .then((r) => r.json())
    .then(start)
    .catch(loadFailed);
}
