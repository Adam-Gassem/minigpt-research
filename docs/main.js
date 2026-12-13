{
  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const show = (ch) => (ch === "\n" ? "↵" : ch === " " ? "␣" : ch);
  const LN2 = Math.log(2);
  const resolved = (name) => {
    // light-dark() needs resolving for canvas: read it back through a real element.
    const probe = document.createElement("span");
    probe.style.color = `var(${name})`;
    document.body.appendChild(probe);
    const c = getComputedStyle(probe).color;
    probe.remove();
    return c;
  };

  // ---------- table of contents: highlight the section in view ----------
  const tocLinks = [...document.querySelectorAll("#toc a")];
  const tocObserver = new IntersectionObserver(
    (entries) => {
      for (const e of entries)
        if (e.isIntersecting)
          tocLinks.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === `#${e.target.id}`));
    },
    { rootMargin: "-20% 0px -70% 0px" }
  );
  tocLinks.forEach((a) => tocObserver.observe(document.querySelector(a.getAttribute("href"))));

  // ---------- copy button ----------
  $("copy").addEventListener("click", async (e) => {
    const b = e.currentTarget;
    try {
      await navigator.clipboard.writeText($("cmd").textContent);
      b.textContent = "Copied";
    } catch {
      b.textContent = "Select to copy";
    }
    setTimeout(() => (b.textContent = "Copy"), 1600);
  });

  // ---------- maths ----------
  const renderMath = () =>
    window.renderMathInElement &&
    renderMathInElement(document.querySelector(".post"), {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
    });
  if (window.renderMathInElement) renderMath();
  else addEventListener("load", renderMath);

  function start(D, R) {
    const run = R.runs[0];
    const V = D.vocab.length;
    const P = D.learned.probs;
    const B = D.baselines;
    const L = D.learned;
    const idx = Object.fromEntries(D.vocab.map((c, i) => [c, i]));

    // inline numbers in the text
    const k = {
      params: (run.config.n_params ?? V * V).toLocaleString("en"),
      time: Math.round(run.final.elapsed_s ?? 3),
      uniform: B.uniform.toFixed(2),
      unigram: B.unigram_val.toFixed(2),
      learnedVal: L.val_loss.toFixed(3),
      learnedTrain: L.train_loss.toFixed(3),
      countVal: B.count_bigram_val.toFixed(3),
      countTrain: B.count_bigram_train.toFixed(3),
      vocab: V,
      initLoss: run.eval.val_loss[0].toFixed(3),
      gap: (L.val_loss - L.train_loss).toFixed(2),
    };
    document.querySelectorAll("[data-k]").forEach((el) => {
      if (k[el.dataset.k] !== undefined) el.textContent = k[el.dataset.k];
    });
    // the summary uses two decimals
    document.querySelector(".summary [data-k=learnedVal]").textContent = L.val_loss.toFixed(2);

    // ---------- figure 1: the ladder ----------
    const rungs = [
      ["Uniform guess", "no parameters, ignores the input", B.uniform],
      ["Unigram", "character frequencies, ignores context", B.unigram_val],
      ["Counting bigram", "pair counts from the training text", B.count_bigram_val],
      ["Trained bigram", `${k.params} parameters, gradient descent`, L.val_loss, true],
    ];
    const top = B.uniform;
    $("ladder").innerHTML = rungs
      .map(
        ([who, what, v, hl], i) => `<div class="rung${hl ? " hl" : ""}">
        <span class="who">${who}<small>${what}</small></span>
        <span class="track"><span class="fill" style="width:${((v / top) * 100).toFixed(1)}%;animation-delay:${i * 0.12}s"></span></span>
        <span class="v">${v.toFixed(3)} <small>(${(v / LN2).toFixed(2)} bpb)</small></span></div>`
      )
      .join("");

    // ---------- data facts ----------
    $("excerpt").textContent = D.excerpt.trimEnd() + "\n…";
    const facts = [
      [D.n_chars.toLocaleString("en"), "characters in the file"],
      [V, "distinct characters"],
      [D.n_train.toLocaleString("en"), "training characters (90%)"],
      [D.n_val.toLocaleString("en"), "validation characters (10%)"],
    ];
    $("facts").innerHTML = facts.map(([n, l]) => `<div class="fact"><span class="n">${n}</span><span class="l">${l}</span></div>`).join("");

    // ---------- figure 2: character frequencies ----------
    const order = D.vocab.map((c, i) => [c, D.char_counts[i]]).sort((a, b) => b[1] - a[1]);
    const total = D.char_counts.reduce((a, b) => a + b, 0);
    let freqHover = -1;
    function drawFreq() {
      const svg = $("freq");
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const left = 44, bottom = 28, topPad = 26;
      const bw = (w - left) / order.length;
      const max = order[0][1];
      let s = "";
      for (const t of [0, 0.05, 0.1, 0.15]) {
        const y = h - bottom - ((t * total) / max) * (h - bottom - topPad);
        if (y < topPad - 2) continue;
        s += `<line x1="${left}" x2="${w}" y1="${y}" y2="${y}" stroke="currentColor" stroke-opacity="0.1"/>`;
        s += `<text x="${left - 8}" y="${y + 4}" font-size="12" text-anchor="end" fill="currentColor" fill-opacity="0.6">${t * 100}%</text>`;
      }
      order.forEach(([c, n], i) => {
        const bh = (n / max) * (h - bottom - topPad);
        const x = left + i * bw;
        s += `<rect x="${x + bw * 0.12}" y="${h - bottom - bh}" width="${Math.max(1, bw * 0.76)}" height="${Math.max(0.5, bh)}" rx="1.5" fill="${i === freqHover ? "var(--accent)" : "currentColor"}" fill-opacity="${i === freqHover ? 1 : i < 10 ? 0.75 : 0.35}"/>`;
        if (bw >= 11 || i < 12)
          s += `<text x="${x + bw / 2}" y="${h - bottom + 16}" font-size="${bw >= 11 ? 12 : 10}" text-anchor="middle" fill="currentColor" fill-opacity="0.75" font-family="var(--mono)">${esc(show(c))}</text>`;
      });
      if (freqHover >= 0) {
        const [c, n] = order[freqHover];
        const x = Math.min(w - 150, Math.max(left, left + freqHover * bw - 40));
        s += `<text x="${x}" y="16" font-size="13" fill="currentColor" font-weight="600">“${esc(show(c))}”: ${n.toLocaleString("en")} times (${((n / total) * 100).toFixed(2)}%)</text>`;
      }
      svg.innerHTML = s;
      svg.onpointermove = (e) => {
        const r = svg.getBoundingClientRect();
        const i = Math.floor((e.clientX - r.left - left) / bw);
        const ni = i >= 0 && i < order.length ? i : -1;
        if (ni !== freqHover) {
          freqHover = ni;
          drawFreq();
        }
      };
      svg.onpointerleave = () => {
        freqHover = -1;
        drawFreq();
      };
    }
    const freqObserver = new ResizeObserver(drawFreq);
    freqObserver.observe($("freq"));

    // ---------- figure 3: vocabulary and encoder ----------
    $("vocab").innerHTML = D.vocab.map((c, i) => `<div class="vc" id="vc-${i}"><b>${esc(show(c))}</b><i>${i}</i></div>`).join("");
    function encode() {
      const text = $("encIn").value;
      const ids = [...text].map((c) => (c in idx ? idx[c] : null));
      document.querySelectorAll(".vc.on").forEach((el) => el.classList.remove("on"));
      ids.forEach((i) => i !== null && $(`vc-${i}`).classList.add("on"));
      const unknown = [...text].filter((c) => !(c in idx));
      $("encOut").textContent = text
        ? `[${ids.map((i) => (i === null ? "?" : i)).join(", ")}]` +
          (unknown.length ? `  ·  not in the vocabulary: ${[...new Set(unknown)].join(" ")}` : "")
        : "Type something above.";
    }
    $("encIn").addEventListener("input", encode);
    encode();

    // ---------- figure 4: a training window ----------
    const corpus = D.excerpt;
    function drawWindow() {
      const T = 16;
      const s0 = Math.floor(Math.random() * (corpus.length - T - 1));
      const x = [...corpus.slice(s0, s0 + T)], y = [...corpus.slice(s0 + 1, s0 + T + 1)];
      let s = `<span class="rl">input</span>${x.map((c) => `<span class="cx">${esc(show(c))}</span>`).join("")}`;
      s += `<span></span>${x.map(() => `<span class="ar">↓</span>`).join("")}`;
      s += `<span class="rl">target</span>${y.map((c) => `<span class="cy">${esc(show(c))}</span>`).join("")}`;
      $("window").innerHTML = s;
    }
    $("newWindow").addEventListener("click", drawWindow);
    drawWindow();

    // ---------- figure 5: the architecture, on the trained weights ----------
    const logits = P.map((row) => row.map((p) => Math.log(Math.max(p, 1e-9))));
    let current = idx.q ?? 0;
    function drawArch() {
      const c = D.vocab[current];
      $("archTok").textContent = show(c);
      $("archId").textContent = `id ${current}`;
      $("archRow").textContent = current;
      const cv = $("archRowViz");
      const ctx = cv.getContext("2d");
      const row = logits[current];
      const lo = Math.min(...row), hi = Math.max(...row);
      const W = cv.clientWidth, H = cv.clientHeight, dpr = devicePixelRatio || 1;
      cv.width = Math.round(W * dpr);
      cv.height = Math.round(H * dpr);
      ctx.scale(dpr, dpr);
      const accent = resolved("--accent"), ink = resolved("--ink");
      const bw = W / V;
      const best = row.indexOf(hi);
      row.forEach((z, j) => {
        const t = (z - lo) / (hi - lo || 1);
        const bh = Math.max(1, t * (H - 2));
        ctx.fillStyle = j === best ? accent : ink;
        ctx.globalAlpha = j === best ? 1 : 0.28;
        ctx.fillRect(j * bw + bw * 0.15, H - bh, Math.max(1, bw * 0.7), bh);
      });
      ctx.globalAlpha = 1;
      const top = P[current].map((p, j) => [p, j]).sort((a, b) => b[0] - a[0]).slice(0, 8);
      $("archProbs").innerHTML = top
        .map(
          ([p, j]) => `<div class="pr"><span class="c">${esc(show(D.vocab[j]))}</span><span class="t"><span class="f" style="width:${(p * 100).toFixed(1)}%"></span></span><span class="p">${(p * 100).toFixed(1)}%</span></div>`
        )
        .join("");
      document.querySelectorAll("#chips button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.i === current)));
    }
    const picks = ["q", "T", ".", " ", "e", "\n", "h"].filter((c) => c in idx);
    $("chips").innerHTML =
      `<span class="lbl">Input character</span>` +
      picks.map((c) => `<button type="button" data-i="${idx[c]}" aria-pressed="false">${esc(show(c))}</button>`).join("");
    $("chips").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      current = +b.dataset.i;
      drawArch();
      drawHeat();
      drawRowBars(null);
    });
    drawArch();

    // ---------- figure 6: training curve ----------
    function drawCurve() {
      const svg = $("curve");
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const steps = run.eval.step, val = run.eval.val_loss;
      const tr = run.train;
      const right = w < 560 ? 92 : 150, left = 44, topPad = 12, bottom = 40;
      const xmax = Math.max(...steps);
      const ymin = 2.3, ymax = 4.3;
      const X = (v) => left + (v / xmax) * (w - left - right);
      const Y = (v) => topPad + (1 - (Math.min(ymax, v) - ymin) / (ymax - ymin)) * (h - topPad - bottom);
      let s = "";
      for (let t = 2.5; t <= 4.25; t += 0.5) {
        s += `<line x1="${left}" x2="${w - right}" y1="${Y(t)}" y2="${Y(t)}" stroke="currentColor" stroke-opacity="0.08"/>`;
        s += `<text x="${left - 8}" y="${Y(t) + 4}" font-size="12" text-anchor="end" fill="currentColor" fill-opacity="0.6">${t.toFixed(1)}</text>`;
      }
      for (let t = 0; t <= xmax; t += 1000)
        s += `<text x="${X(t)}" y="${h - 20}" font-size="12" text-anchor="middle" fill="currentColor" fill-opacity="0.6">${t.toLocaleString("en")}</text>`;
      s += `<text x="${(left + w - right) / 2}" y="${h - 2}" font-size="12" text-anchor="middle" fill="currentColor" fill-opacity="0.6">training step</text>`;
      const refs = [
        [B.uniform, "uniform, ln 65"],
        [B.unigram_val, "unigram"],
        [B.count_bigram_val, "counting bigram"],
      ];
      for (const [v, name] of refs) {
        s += `<line x1="${left}" x2="${w - right}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="4 4"/>`;
        s += `<text x="${w - right + 8}" y="${Y(v) - (name === "counting bigram" ? 8 : -4)}" font-size="12" fill="currentColor" fill-opacity="0.7">${name}</text>`;
      }
      // per-step training loss (noisy, single batches)
      const tp = tr.step.map((x, i) => [x, tr.train_loss[i]]).filter((p) => p[1] != null);
      s += `<polyline points="${tp.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ")}" fill="none" stroke="currentColor" stroke-opacity="0.3" stroke-width="1.2"/>`;
      // validation estimate
      s += `<polyline points="${steps.map((x, i) => `${X(x).toFixed(1)},${Y(val[i]).toFixed(1)}`).join(" ")}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>`;
      steps.forEach((x, i) => (s += `<circle cx="${X(x)}" cy="${Y(val[i])}" r="3.5" fill="var(--accent)"/>`));
      const last = steps.length - 1;
      s += `<text x="${w - right + 8}" y="${Y(val[last]) + 16}" font-size="12" fill="var(--accent)" font-weight="600">validation</text>`;
      s += `<text x="${X(tp[Math.floor(tp.length * 0.12)][0]) + 6}" y="${Y(3.05)}" font-size="12" fill="currentColor" fill-opacity="0.6">training batches</text>`;
      svg.innerHTML = s;
    }
    const curveObserver = new ResizeObserver(drawCurve);
    curveObserver.observe($("curve"));

    // ---------- hyperparameters ----------
    const c = run.config;
    const hp = [
      ["Optimizer", "AdamW, PyTorch defaults (β = 0.9, 0.999; weight decay 0.01)"],
      ["Learning rate", `${c.lr}, constant`],
      ["Batch", `${c.batch_size} windows × ${c.block_size} characters = ${(c.batch_size * c.block_size).toLocaleString("en")} predictions per step`],
      ["Steps", `${c.steps.toLocaleString("en")} (${((c.steps * c.batch_size * c.block_size) / 1e6).toFixed(1)}M characters seen, about ${Math.round((c.steps * c.batch_size * c.block_size) / D.n_train)} passes over the training text)`],
      ["Initialisation", "Normal, standard deviation 0.02"],
      ["Hardware and time", `One NVIDIA RTX 4080 SUPER, ${run.final.elapsed_s.toFixed(1)} s including evaluation`],
      ["Seed", `${c.seed}`],
    ];
    $("hp").innerHTML = hp.map(([a, b]) => `<tr><td>${a}</td><td>${esc(b)}</td></tr>`).join("");

    // ---------- figure 7: learned table ----------
    const heat = $("heat");
    let heatHover = null;
    function heatGeom() {
      const size = heat.clientWidth;
      const pad = 18; // room for the character labels
      return { size, pad, cell: (size - pad) / V };
    }
    function drawHeat() {
      const { size, pad, cell } = heatGeom();
      if (!size) return;
      const dpr = devicePixelRatio || 1;
      heat.width = Math.round(size * dpr);
      heat.height = Math.round(size * dpr);
      const ctx = heat.getContext("2d");
      ctx.scale(dpr, dpr);
      const accentCss = resolved("--accent");
      const accent = accentCss.match(/\d+(\.\d+)?/g).slice(0, 3).map(Number);
      const ink = resolved("--ink"), panel = resolved("--panel");
      const mono = getComputedStyle(document.documentElement).getPropertyValue("--mono");
      ctx.fillStyle = resolved("--bg");
      ctx.fillRect(pad, pad, size - pad, size - pad);
      for (let i = 0; i < V; i++)
        for (let j = 0; j < V; j++) {
          const a = Math.sqrt(P[i][j]);
          if (a < 0.02) continue;
          ctx.fillStyle = `rgba(${accent.join(",")},${Math.min(1, a * 1.15)})`;
          ctx.fillRect(pad + j * cell, pad + i * cell, Math.ceil(cell), Math.ceil(cell));
        }
      ctx.strokeStyle = ink;
      ctx.globalAlpha = 0.18;
      ctx.lineWidth = 1;
      for (const b of [13, 39]) {
        ctx.beginPath();
        ctx.moveTo(pad + b * cell, pad);
        ctx.lineTo(pad + b * cell, size);
        ctx.moveTo(pad, pad + b * cell);
        ctx.lineTo(size, pad + b * cell);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      const sel = heatHover ?? [current, -1];
      ctx.strokeStyle = ink;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(pad + 0.75, pad + sel[0] * cell, size - pad - 1.5, cell);
      if (sel[1] >= 0) ctx.strokeRect(pad + sel[1] * cell, pad + 0.75, cell, size - pad - 1.5);
      // character labels: every row and column when the cells are big enough, else only the selected ones
      const all = cell >= 7;
      const fs = Math.min(10, Math.max(7, cell * 1.05));
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let k = 0; k < V; k++) {
        const isRow = k === sel[0], isCol = k === sel[1];
        const label = show(D.vocab[k]);
        for (const [on, x, y] of [
          [isCol, pad + (k + 0.5) * cell, pad / 2],
          [isRow, pad / 2, pad + (k + 0.5) * cell],
        ]) {
          if (!all && !on) continue;
          ctx.font = on ? `700 ${Math.max(11, fs + 1)}px ${mono}` : `${fs}px ${mono}`;
          ctx.fillStyle = on ? accentCss : ink;
          ctx.globalAlpha = on ? 1 : 0.55;
          if (on) {
            ctx.save();
            ctx.globalAlpha = 1;
            ctx.fillStyle = panel;
            ctx.fillRect(x - 8, y - 8, 16, 16);
            ctx.restore();
            ctx.fillStyle = accentCss;
          }
          ctx.fillText(label, x, y + 0.5);
        }
      }
      ctx.globalAlpha = 1;
    }
    function heatCell(e) {
      const r = heat.getBoundingClientRect();
      const { pad, cell } = heatGeom();
      const j = Math.floor((e.clientX - r.left - pad) / cell);
      const i = Math.floor((e.clientY - r.top - pad) / cell);
      return i >= 0 && i < V && j >= 0 && j < V ? [i, j] : null;
    }
    function readHeat(cellIJ) {
      if (!cellIJ) {
        $("heatRead").textContent = "Hover over the table";
        return;
      }
      const [i, j] = cellIJ;
      $("heatRead").innerHTML = `After <span class="mono">${esc(show(D.vocab[i]))}</span>, the model gives <span class="mono">${esc(show(D.vocab[j]))}</span> ${(P[i][j] * 100).toFixed(P[i][j] < 0.01 ? 2 : 1)}%`;
    }
    heat.addEventListener("pointermove", (e) => {
      heatHover = heatCell(e);
      readHeat(heatHover);
      drawRowBars(heatHover);
      drawHeat();
    });
    heat.addEventListener("pointerleave", () => {
      heatHover = null;
      readHeat(null);
      drawRowBars(null);
      drawHeat();
    });
    heat.addEventListener("click", (e) => {
      const ij = heatCell(e);
      if (!ij) return;
      current = ij[0];
      drawArch();
      readHeat(ij);
      drawRowBars(ij);
      drawHeat();
    });
    const qi = idx.q, ui = idx.u, dot = idx["."], nl = idx["\n"];
    $("heatFacts").textContent =
      `Two rows stand out: after “q” the model puts ${(P[qi][ui] * 100).toFixed(1)}% on “u”, and after a full stop it puts ` +
      `${(P[dot][nl] * 100).toFixed(0)}% on a newline. Both are learned from data, not written into the code.`;
    // bar chart of the row being hovered (or the selected row), plus the hovered column if it is not in the top 5
    function drawRowBars(cellIJ) {
      const [i, col] = cellIJ ?? [current, -1];
      const top = P[i].map((p, j) => [p, j]).sort((x, y) => y[0] - x[0]).slice(0, 5);
      if (col >= 0 && !top.some(([, j]) => j === col)) top.push([P[i][col], col]);
      $("heatBars").innerHTML =
        `<p class="rbh">After <span class="mono">${esc(show(D.vocab[i]))}</span>, the most likely next characters</p>` +
        top
          .map(
            ([p, j]) => `<div class="pr${j === col ? " on" : ""}"><span class="c">${esc(show(D.vocab[j]))}</span><span class="t"><span class="f" style="width:${(p * 100).toFixed(1)}%"></span></span><span class="p">${(p * 100).toFixed(p < 0.01 ? 2 : 1)}%</span></div>`
          )
          .join("");
    }
    drawRowBars(null);
    const heatObserver = new ResizeObserver(drawHeat);
    heatObserver.observe(heat);

    // ---------- figure 8: sampler running the trained table ----------
    function sample(n, tau) {
      let prev = idx["\n"], out = "";
      for (let t = 0; t < n; t++) {
        const z = logits[prev].map((v) => v / tau);
        const m = Math.max(...z);
        const e = z.map((v) => Math.exp(v - m));
        const sum = e.reduce((a, b) => a + b, 0);
        let r = Math.random() * sum, j = 0;
        while ((r -= e[j]) > 0 && j < V - 1) j++;
        out += D.vocab[j];
        prev = j;
      }
      return out;
    }
    const gen = () => ($("sample").textContent = sample(360, +$("temp").value));
    $("gen").addEventListener("click", gen);
    $("temp").addEventListener("input", (e) => {
      $("tempOut").textContent = (+e.target.value).toFixed(1);
      gen();
    });
    gen();

    // redraw canvases when the theme changes
    const themeObserver = new MutationObserver(() => {
      drawArch();
      drawHeat();
    });
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      drawArch();
      drawHeat();
    });
  }

  Promise.all([fetch("data/shakespeare.json").then((r) => r.json()), fetch("data/runs.json").then((r) => r.json())])
    .then(([D, R]) => start(D, R))
    .catch((err) => {
      console.error(err);
      const p = document.createElement("p");
      p.textContent = "The figures need the data files. Serve the docs folder over HTTP: python -m http.server -d docs";
      document.querySelector(".summary").after(p);
    });
}
