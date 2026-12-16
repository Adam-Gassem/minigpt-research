{
  const { $, esc, show, LN2, resolved, rgb, onTheme, hidpi, loadFailed } = MG;
  const fmt = (n) => n.toLocaleString("en");
  const pct = (p) => (p >= 0.995 ? "100" : p < 0.0005 ? "0" : p < 0.01 ? (p * 100).toFixed(1) : Math.round(p * 100).toString());

  // diverging colour: blue for positive, orange for negative, blended over the background
  function diverging() {
    const pos = rgb("--accent"), neg = rgb("--neg"), bg = rgb("--bg");
    return (v) => {
      const a = Math.min(1, Math.abs(v));
      const c = v >= 0 ? pos : neg;
      return `rgb(${c.map((x, i) => Math.round(bg[i] + (x - bg[i]) * a)).join(",")})`;
    };
  }
  function sequential() {
    const c = rgb("--accent"), bg = rgb("--bg");
    return (v) => `rgb(${c.map((x, i) => Math.round(bg[i] + (x - bg[i]) * Math.min(1, Math.max(0, v)))).join(",")})`;
  }

  function start(G, R, D) {
    const runs = Object.fromEntries(R.runs.map((r) => [r.name, r]));
    const gptRun = runs[G.run], overRun = runs[G.overfit?.run], bigramRun = runs["shakespeare-bigram-s0"];
    const cfg = G.config, P = G.params;
    const decode = (s) => [...s].map((ch) => G.attention.alphabet.indexOf(ch) / 63);

    // ---------- inline numbers ----------
    const nTrain = D.n_train;
    const tokensPerStep = gptRun.config.batch_size * gptRun.config.block_size;
    const evalSteps = overRun.eval.step, evalVal = overRun.eval.val_loss;
    const bestI = evalVal.indexOf(Math.min(...evalVal));
    const layer2 = G.head_stats[1].map((h) => h.distance);
    const prevHeads = G.head_stats[0].filter((h) => h.prev > 0.9).length;
    const words = ["no heads", "one head", "two heads", "three heads", "four heads", "five heads", "six heads"];
    const step = G.step;
    const k = {
      bigramVal: D.learned.val_loss.toFixed(2),
      gptVal: G.loss.val.toFixed(2),
      gptTime: Math.round(gptRun.final.elapsed_s),
      gptParamsM: `${(P.total / 1e6).toFixed(1)}M`,
      attnParams: fmt(P.attn),
      mlpParams: fmt(P.mlp),
      posParams: fmt(P.pos_emb),
      tokParams: fmt(P.tok_emb),
      headDim: cfg.head_dim,
      stepT: step.text.length,
      stepName: `layer ${step.layer + 1}, head ${step.head + 1}`,
      rawStd: `${Math.round(Math.min(...G.score_std))} to ${Math.round(Math.max(...G.score_std))}`,
      prevHeads: words[prevHeads],
      l2Dist: `${Math.round(Math.min(...layer2))} to ${Math.round(Math.max(...layer2))}`,
      induction: "3%",
      logitStd: G.init.logit_std.toFixed(3),
      initPred: G.init.predicted_loss.toFixed(3),
      initObs: gptRun.eval.val_loss[0].toFixed(3),
      bestStep: fmt(evalSteps[bestI]),
      stepsPerEpoch: Math.round(nTrain / tokensPerStep),
      epochsBest: Math.round((evalSteps[bestI] * tokensPerStep) / nTrain),
      blockParams: fmt(P.block),
      overTrain: G.overfit.train.toFixed(3),
      overVal: G.overfit.val.toFixed(3),
    };
    const RSd = G.residual_study, RR = RSd.runs, PR = RSd.probes;
    const ur = PR.res.init.update_ratio;
    Object.assign(k, {
      res1: RR["1-res"].val.toFixed(3),
      nores1: RR["1-nores"].val.toFixed(3),
      nores6: RR["6-nores"].val.toFixed(2),
      res2: RR["2-res"].val.toFixed(2),
      nores2s0: RR["2-nores"].seeds[0].val.toFixed(2),
      nores2s1: RR["2-nores"].seeds[1]?.val.toFixed(2),
      seedGap: Math.max(...["1-res", "2-res", "6-res"].map((key) => {
        const v = RR[key].seeds.map((r) => r.val);
        return Math.max(...v) - Math.min(...v);
      })).toFixed(3),
      spreadNoInit: PR.nores.init.spread.at(-1).toFixed(2),
      spreadResInit: PR.res.init.spread.at(-1).toFixed(2),
      initAttn: `${Math.min(...ur.map((r) => r[0])).toFixed(2)} to ${Math.max(...ur.map((r) => r[0])).toFixed(2)}`,
      initMlpMax: ur[0][1].toFixed(1),
      initMlpMin: ur.at(-1)[1].toFixed(1),
    });
    document.querySelectorAll("[data-k]").forEach((el) => {
      if (k[el.dataset.k] !== undefined) el.textContent = k[el.dataset.k];
    });

    // ---------- figure 1: the ladder ----------
    const B = D.baselines;
    const rungs = [
      ["Uniform guess", "ignores the input", B.uniform],
      ["Unigram", "character frequencies", B.unigram_val],
      ["Bigram", "the previous character, Part 1", D.learned.val_loss],
      ["Transformer", `${k.gptParamsM} parameters, 256 characters of context`, G.loss.val, true],
    ];
    $("ladder").innerHTML = rungs
      .map(
        ([who, what, v, hl], i) => `<div class="rung${hl ? " hl" : ""}">
        <span class="who">${who}<small>${what}</small></span>
        <span class="track"><span class="fill" style="width:${((v / B.uniform) * 100).toFixed(1)}%;animation-delay:${i * 0.12}s"></span></span>
        <span class="v">${v.toFixed(3)} <small>(${(v / LN2).toFixed(2)} bpb)</small></span></div>`
      )
      .join("");

    // ---------- figure 2: architecture ----------
    const C = cfg.n_embd, V = cfg.vocab_size, L = cfg.n_layer;
    const parts = {
      tok: ["Token embedding", "(B, T) → (B, T, 384)", P.tok_emb, "A table with one learned 384-number vector per character. The output layer reuses it.", "#overview"],
      pos: ["Position embedding", "(T) → (T, 384)", P.pos_emb, "A learned vector for each position 0 to 255, added to the character's vector so that attention can tell positions apart.", "#positions"],
      ln1: ["LayerNorm", "(B, T, 384) → (B, T, 384)", P.ln / 2, "Rescales each position's vector to zero mean and unit variance across its 384 features, then applies a learned gain and bias.", "#block"],
      attn: ["Causal self-attention", "(B, T, 384) → (B, T, 384)", P.attn, "Six heads of size 64. Each position scores every earlier position with q · k, and takes the softmax-weighted average of their values.", "#qkv"],
      ln2: ["LayerNorm", "(B, T, 384) → (B, T, 384)", P.ln / 2, "The same normalisation, before the MLP. Each LayerNorm has its own gain and bias.", "#block"],
      mlp: ["MLP", "384 → 1536 → 384, per position", P.mlp, "Expands each vector four times, applies GELU, and projects back. It works on each position separately.", "#block"],
      block: ["Transformer block, × 6", "(B, T, 384) → (B, T, 384)", P.block, `Attention then MLP, each added to the residual stream. Six blocks with separate weights hold ${fmt(P.block * L)} of the ${fmt(P.total)} parameters.`, "#block"],
      lnf: ["Final LayerNorm", "(B, T, 384) → (B, T, 384)", P.ln_f, "The residual stream is never normalised itself, so it is normalised once before the output layer.", "#block"],
      head: ["Output layer", "(B, T, 384) → (B, T, 65)", 0, "Logits for the 65 characters: the dot product of the final vector with each character's embedding. Its weights are the token embedding matrix, so it adds no parameters.", "#block"],
      res: ["Residual connection", "(B, T, 384) + (B, T, 384)", 0, "Adds a sublayer's output to the stream it read from, instead of replacing the stream. There are two per block, twelve in all. The straight vertical line that bypasses each sublayer is the identity path.", "#residual"],
      soft: ["Softmax", "(B, T, 65)", 0, "Turns the logits at each position into a distribution over the next character. Training minimises the cross-entropy of the true next character.", "#results"],
    };
    let archSel = "attn";
    function box(id, x, y, w, h, title, sub) {
      return `<g class="ab${archSel === id ? " on" : ""}" data-id="${id}" tabindex="0" role="button" aria-label="${esc(title)}">
        <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="9"/>
        <text class="at" x="${x + w / 2}" y="${y + (sub ? h / 2 - 3 : h / 2 + 5)}">${esc(title)}</text>
        ${sub ? `<text class="as" x="${x + w / 2}" y="${y + h / 2 + 15}">${esc(sub)}</text>` : ""}</g>`;
    }
    const plus = (x, y) => `<g class="plus ab${archSel === "res" ? " on" : ""}" data-id="res" tabindex="0" role="button" aria-label="Residual connection"><circle cx="${x}" cy="${y}" r="10"/><path d="M${x - 5} ${y}h10M${x} ${y - 5}v10"/></g>`;
    function drawArch() {
      const s = [];
      s.push(`<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="10" markerHeight="10" markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="ahead"/></marker></defs>`);
      s.push(`<g class="blockframe${archSel === "block" ? " on" : ""}" data-id="block" tabindex="0" role="button" aria-label="Transformer block"><rect x="16" y="150" width="568" height="302" rx="14"/><text class="at" x="568" y="176" text-anchor="end">Block × 6</text></g>`);
      s.push(`<text class="as" x="150" y="20">character ids  (B, T)</text>`);
      // [path, class]: "al" are ordinary connections, "skip" is the residual stream itself, which runs
      // straight past each sublayer to the ⊕ where the sublayer's output is added back
      const lines = [
        ["M150 28V44", "al"], ["M150 96V114", "al"], ["M445 96V126H162", "al"],
        ["M150 138V288", "skip"], ["M150 200H328", "al"], ["M445 215V227", "al"], ["M445 285V300H162", "al"],
        ["M150 312V422", "skip"], ["M150 335H328", "al"], ["M445 350V362", "al"], ["M445 420V434H162", "al"],
        ["M150 446V474", "skip"], ["M150 508V526", "al"], ["M150 578V596", "al"], ["M150 630V650", "al"],
      ];
      lines.forEach(([d, cls]) => s.push(`<path class="${cls}" d="${d}" marker-end="url(#ah)"/>`));
      for (const y of [200, 335]) s.push(`<circle class="junction" cx="150" cy="${y}" r="4"/>`);
      for (const y of [252, 386]) s.push(`<text class="as en" x="140" y="${y}">residual</text><text class="as en" x="140" y="${y + 16}">connection</text>`);
      s.push(`<path class="tie" d="M48 553H32V71H48"/>`);
      s.push(`<text class="as st" x="162" y="143">residual stream (B, T, 384)</text>`);
      s.push(box("tok", 50, 46, 200, 50, "Token embedding", "65 × 384"));
      s.push(box("pos", 330, 46, 230, 50, "Position embedding", "256 × 384"));
      s.push(plus(150, 126));
      s.push(box("ln1", 330, 185, 230, 30, "LayerNorm"));
      s.push(box("attn", 330, 229, 230, 56, "Causal self-attention", "6 heads × 64"));
      s.push(plus(150, 300));
      s.push(box("ln2", 330, 320, 230, 30, "LayerNorm"));
      s.push(box("mlp", 330, 364, 230, 56, "MLP", "384 → 1536 → 384"));
      s.push(plus(150, 434));
      s.push(box("lnf", 50, 476, 200, 32, "LayerNorm"));
      s.push(box("head", 50, 528, 200, 50, "Linear", "384 → 65, tied"));
      s.push(box("soft", 50, 598, 200, 32, "Softmax"));
      s.push(`<text class="as" x="150" y="672">p(next character)  (B, T, 65)</text>`);
      $("archSvg").innerHTML = s.join("");
      const [title, shape, params, text, href] = parts[archSel];
      $("archInfo").innerHTML = `<p class="readout">${esc(title)}</p>
        <dl class="kv"><dt>Shape</dt><dd>${esc(shape)}</dd><dt>Parameters</dt><dd>${params ? fmt(params) : "none"}${archSel === "block" ? " per block" : ""}</dd></dl>
        <p class="hint">${esc(text)}</p><p class="hint"><a href="${href}">Read the section</a></p>`;
    }
    const pickArch = (e) => {
      const g = e.target.closest("[data-id]");
      if (!g) return;
      archSel = g.dataset.id;
      drawArch();
      $("archSvg").querySelector(`[data-id="${archSel}"]`)?.focus({ preventScroll: true });
    };
    $("archSvg").addEventListener("click", pickArch);
    $("archSvg").addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        pickArch(e);
      }
    });
    drawArch();

    // ---------- figure 3: averaging as a matrix product ----------
    {
      const n = 6, xs = [2, 0, 4, 1, 3, 2];
      const cells = (fn) =>
        Array.from({ length: n }, (_, t) => Array.from({ length: n }, (_, s) => fn(t, s)).join("")).join("");
      const scores = cells((t, s) => `<span class="${s > t ? "fut" : ""}">${s > t ? "−∞" : "0"}</span>`);
      const weights = cells((t, s) => {
        const w = s > t ? 0 : 1 / (t + 1);
        return `<span style="--w:${w}" class="${s > t ? "fut" : "w"}">${s > t ? "0" : w.toFixed(2)}</span>`;
      });
      const ys = xs.map((_, t) => xs.slice(0, t + 1).reduce((a, b) => a + b, 0) / (t + 1));
      const bars = (vals, cls) =>
        vals.map((v) => `<span class="sb ${cls}"><i style="height:${(v / 4) * 100}%"></i><b>${Number.isInteger(v) ? v : v.toFixed(2)}</b></span>`).join("");
      $("avg").innerHTML = `
        <div class="ap"><p class="plab">Scores with the mask</p><div class="m6">${scores}</div></div>
        <div class="ap"><p class="plab">softmax of each row</p><div class="m6">${weights}</div></div>
        <div class="ap"><p class="plab">Input <span class="m">$x$</span> and output <span class="m">$y = Ax$</span></p>
          <div class="seq">${bars(xs, "in")}</div><div class="seq">${bars(ys, "out")}</div></div>`;
      window.renderMathInElement?.($("avg"), { delimiters: [{ left: "$", right: "$", display: false }], throwOnError: false });
    }

    // ---------- figure 4: one head, step by step ----------
    const T4 = step.text.length, d4 = step.q[0].length;
    const raw = step.q.map((q) => step.k.map((kk) => q.reduce((a, qi, i) => a + qi * kk[i], 0)));
    const scaled = raw.map((r) => r.map((v) => v / Math.sqrt(d4)));
    const masked = scaled.map((r, t) => r.map((v, s) => (s > t ? -Infinity : v)));
    const weights4 = masked.map((r) => {
      const m = Math.max(...r.filter(Number.isFinite));
      const e = r.map((v) => (Number.isFinite(v) ? Math.exp(v - m) : 0));
      const z = e.reduce((a, b) => a + b, 0);
      return e.map((v) => v / z);
    });
    const stages = [
      ["q · k", raw],
      ["÷ √d", scaled],
      ["mask", masked],
      ["softmax", weights4],
    ];
    let stage = 0, row4 = Math.min(6, T4 - 1);
    $("stages").innerHTML = stages
      .map(([name], i) => `<button type="button" data-i="${i}" aria-pressed="${i === stage}"><span class="sn">${i + 1}</span>${name}</button>`)
      .join("");
    $("stages").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      stage = +b.dataset.i;
      drawStep();
    });
    function drawQK(cv, M, rowsOn) {
      const w = cv.clientWidth;
      if (!w) return;
      const lab = 18, rh = 13, h = M.length * rh;
      const ctx = hidpi(cv, w, h);
      const col = diverging();
      const maxAbs = Math.max(...M.flat().map(Math.abs));
      const cw = (w - lab) / M[0].length;
      M.forEach((r, t) => {
        ctx.globalAlpha = rowsOn(t) ? 1 : 0.25;
        r.forEach((v, i) => {
          ctx.fillStyle = col(v / maxAbs);
          ctx.fillRect(lab + i * cw, t * rh, Math.ceil(cw), rh - 1);
        });
        ctx.fillStyle = resolved("--ink");
        ctx.font = `11px ${getComputedStyle(document.documentElement).getPropertyValue("--mono")}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(show(step.text[t]), lab / 2, t * rh + rh / 2);
      });
      ctx.globalAlpha = 1;
    }
    function drawStep() {
      document.querySelectorAll("#stages button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.i === stage)));
      const M = stages[stage][1];
      const finite = M.flat().filter(Number.isFinite);
      const maxAbs = Math.max(...finite.map(Math.abs));
      const col = diverging(), seq = sequential();
      const compact = $("mat").clientWidth < 440;
      $("mat").classList.toggle("compact", compact);
      let h = `<span class="corner"></span>` + [...step.text].map((c) => `<span class="cl">${esc(show(c))}</span>`).join("");
      M.forEach((r, t) => {
        h += `<button type="button" class="rl${t === row4 ? " on" : ""}" data-t="${t}" aria-label="Row ${t}">${esc(show(step.text[t]))}</button>`;
        r.forEach((v, s) => {
          let txt, bg, cls = "";
          if (!Number.isFinite(v)) {
            txt = "−∞";
            cls = "fut";
          } else if (stage === 3) {
            txt = s > t ? "0" : pct(v);
            bg = s > t ? "" : seq(Math.sqrt(v));
            if (s > t) cls = "fut";
          } else {
            txt = Math.abs(v) >= 10 || (compact && stage === 0) ? v.toFixed(0) : v.toFixed(1);
            bg = col((v / maxAbs) * 0.85);
          }
          const strong = stage === 3 ? v > 0.5 : Math.abs(v) / maxAbs > 0.6;
          h += `<span class="cell ${cls}${t === row4 ? " sel" : ""}${strong ? " hi" : ""}" data-t="${t}" style="${bg ? `background:${bg}` : ""}">${txt}</span>`;
        });
      });
      $("mat").style.setProperty("--n", T4);
      $("mat").innerHTML = h;
      drawQK($("qCanvas"), step.q, (t) => t === row4);
      drawQK($("kCanvas"), step.k, (t) => stage < 2 || t <= row4);

      // the selected row in detail
      const r = M[row4];
      const c = step.text[row4];
      $("stepRead").innerHTML = `Query at position ${row4}, <span class="mono">${esc(show(c))}</span>`;
      const fin = r.filter(Number.isFinite);
      const rowMax = Math.max(...fin.map(Math.abs)) || 1;
      $("stepBars").innerHTML = r
        .map((v, s) => {
          const ok = Number.isFinite(v);
          const w = !ok ? 0 : stage === 3 ? v * 100 : (Math.abs(v) / rowMax) * 100;
          const neg = ok && v < 0 && stage < 3;
          const val = !ok ? "−∞" : stage === 3 ? `${pct(v)}%` : v.toFixed(2);
          return `<div class="pr${ok ? "" : " off"}"><span class="c">${esc(show(step.text[s]))}</span><span class="t"><span class="f${neg ? " neg" : ""}" style="width:${w.toFixed(1)}%"></span></span><span class="p">${val}</span></div>`;
        })
        .join("");
      const std = Math.sqrt(fin.reduce((a, v) => a + v * v, 0) / fin.length - (fin.reduce((a, v) => a + v, 0) / fin.length) ** 2);
      const top = weights4[row4].map((w, s) => [w, s]).sort((a, b) => b[0] - a[0]);
      const notes = [
        `Row ${row4} holds q·k for every key, including the ${T4 - 1 - row4} after this position: the product computes them all. These scores have a standard deviation of ${std.toFixed(1)}.`,
        `Divided by √${d4} = ${Math.sqrt(d4)}. The order of the scores is unchanged; only their spread shrinks, which keeps the softmax from saturating.`,
        `The ${T4 - 1 - row4} keys after position ${row4} are set to −∞, so they will get a weight of exactly zero.`,
        `The weights sum to one. Position ${row4} takes ${pct(top[0][0])}% of its output from position ${top[0][1]} (<span class="mono">${esc(show(step.text[top[0][1]]))}</span>)${row4 > 0 ? ", the character just before it" : ""}: y = ${top
          .slice(0, 3)
          .filter(([w]) => w > 0.005)
          .map(([w, s]) => `${w.toFixed(2)}·v<sub>${s}</sub>`)
          .join(" + ")}${top[2] && top[2][0] > 0.005 ? " + …" : ""}.`,
      ];
      if (stage === 3 && top[0][1] !== row4 - 1) notes[3] = notes[3].replace(", the character just before it", "");
      $("stepNote").innerHTML = notes[stage];
    }
    $("mat").addEventListener("click", (e) => {
      const el = e.target.closest("[data-t]");
      if (!el) return;
      row4 = +el.dataset.t;
      drawStep();
    });
    new ResizeObserver(() => drawStep()).observe($("qCanvas"));

    // ---------- figure 5: why divide by sqrt(d) (a simulation) ----------
    let seed = 7, scaleOn = true;
    function gaussians(n, sd) {
      // mulberry32 + Box-Muller, seeded so the figure is stable
      let a = sd >>> 0;
      const rand = () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
      return Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()));
    }
    function drawScale() {
      const d = 2 ** +$("dSlider").value;
      $("dOut").textContent = d;
      const g = gaussians(17 * 1024, seed);
      const q = g.slice(0, d);
      const scores = Array.from({ length: 16 }, (_, j) => {
        const kk = g.slice(1024 * (j + 1), 1024 * (j + 1) + d);
        const dot = q.reduce((a, v, i) => a + v * kk[i], 0);
        return scaleOn ? dot / Math.sqrt(d) : dot;
      });
      const m = Math.max(...scores);
      const e = scores.map((s) => Math.exp(s - m));
      const z = e.reduce((a, b) => a + b, 0);
      const w = e.map((v) => v / z);
      $("scaleBars").innerHTML = w
        .map((p) => `<span class="vb"><i style="height:${Math.max(0.5, p * 100)}%"></i><b>${pct(p)}</b></span>`)
        .join("");
      const mean = scores.reduce((a, b) => a + b, 0) / 16;
      const sd = Math.sqrt(scores.reduce((a, b) => a + (b - mean) ** 2, 0) / 16);
      $("scaleRead").textContent =
        `Scores have a standard deviation of ${sd.toFixed(1)} here (expected ${scaleOn ? "1" : `√${d} ≈ ${Math.sqrt(d).toFixed(1)}`}). ` +
        `The largest weight is ${pct(Math.max(...w))}%; a uniform softmax would give each key 6%.`;
      $("scaleToggle").setAttribute("aria-pressed", String(scaleOn));
    }
    $("dSlider").addEventListener("input", drawScale);
    $("scaleToggle").addEventListener("click", () => {
      scaleOn = !scaleOn;
      drawScale();
    });
    $("reroll").addEventListener("click", () => {
      seed += 1;
      drawScale();
    });
    drawScale();

    // ---------- figure 6: every head on the passage ----------
    const text = G.attention.text, T6 = text.length;
    const maps = G.attention.maps.map((layer) => layer.map(decode));
    const at = (m, t, s) => m[(t * (t + 1)) / 2 + s];
    let selL = step.layer, selH = step.head, selT = text.lastIndexOf("neighbour") + 4;
    function drawThumb(cv, m, on) {
      const w = cv.clientWidth;
      if (!w) return;
      const ctx = hidpi(cv, w, w);
      const seq = sequential();
      ctx.fillStyle = resolved("--bg");
      ctx.fillRect(0, 0, w, w);
      const c = w / T6;
      for (let t = 0; t < T6; t++)
        for (let s = 0; s <= t; s++) {
          const v = at(m, t, s);
          if (v < 0.02) continue;
          ctx.fillStyle = seq(Math.sqrt(v));
          ctx.fillRect(s * c, t * c, Math.ceil(c), Math.ceil(c));
        }
      cv.classList.toggle("on", on);
    }
    const grid = $("headGrid");
    grid.innerHTML =
      `<span></span>` +
      Array.from({ length: cfg.n_head }, (_, h) => `<span class="gl">${h + 1}</span>`).join("") +
      maps
        .map(
          (layer, l) =>
            `<span class="gl">${l + 1}</span>` +
            layer.map((_, h) => `<button type="button" class="thumb" data-l="${l}" data-h="${h}" aria-label="Layer ${l + 1}, head ${h + 1}"><canvas></canvas></button>`).join("")
        )
        .join("");
    const thumbs = [...grid.querySelectorAll(".thumb")];
    const drawThumbs = () => thumbs.forEach((b) => drawThumb(b.firstChild, maps[+b.dataset.l][+b.dataset.h], +b.dataset.l === selL && +b.dataset.h === selH));
    grid.addEventListener("click", (e) => {
      const b = e.target.closest(".thumb");
      if (!b) return;
      selL = +b.dataset.l;
      selH = +b.dataset.h;
      drawThumbs();
      drawPassage();
    });
    $("passage").innerHTML = [...text]
      .map((c, i) => `<span data-i="${i}">${c === "\n" ? '<em>↵</em>' : esc(c)}</span>${c === "\n" ? "<br>" : ""}`)
      .join("");
    const spans = [...$("passage").querySelectorAll("span")];
    function drawPassage() {
      const m = maps[selL][selH];
      const c = rgb("--accent");
      spans.forEach((el, s) => {
        const v = s <= selT ? at(m, selT, s) : 0;
        el.style.background = v > 0.01 ? `rgba(${c.join(",")},${Math.min(0.85, Math.sqrt(v) * 0.9)})` : "";
        el.classList.toggle("q", s === selT);
        el.classList.toggle("fut", s > selT);
      });
      const st = G.head_stats[selL][selH];
      const best = Array.from({ length: selT + 1 }, (_, s) => [at(m, selT, s), s]).sort((a, b) => b[0] - a[0])[0];
      $("headRead").innerHTML = `Layer ${selL + 1}, head ${selH + 1}: <span class="mono">${esc(show(text[selT]))}</span> looks most at <span class="mono">${esc(show(text[best[1]]))}</span>, ${selT - best[1]} back (${pct(best[0])}%)`;
      $("headStats").textContent =
        `On validation text this head puts ${pct(st.prev)}% of its weight on the previous character and ${pct(st.self)}% on the current one, ` +
        `and looks back ${st.distance.toFixed(1)} characters on average.`;
    }
    $("passage").addEventListener("pointerover", (e) => {
      const el = e.target.closest("[data-i]");
      if (!el) return;
      selT = +el.dataset.i;
      drawPassage();
    });
    $("passage").addEventListener("click", (e) => {
      const el = e.target.closest("[data-i]");
      if (!el) return;
      selT = +el.dataset.i;
      drawPassage();
    });
    new ResizeObserver(drawThumbs).observe(grid);
    drawPassage();

    // ---------- figure 7: position embeddings ----------
    const PS = G.pos_sim, N7 = PS.size;
    const sim = [...PS.levels].map((ch) => (G.attention.alphabet.indexOf(ch) / 63) * 2 - 1);
    const posCv = $("posCanvas");
    function drawPos() {
      const w = posCv.clientWidth;
      if (!w) return;
      const off = document.createElement("canvas");
      off.width = off.height = N7;
      const octx = off.getContext("2d");
      const img = octx.createImageData(N7, N7);
      const col = diverging();
      const cache = new Map();
      for (let i = 0; i < N7 * N7; i++) {
        const v = sim[i];
        let c = cache.get(v);
        if (!c) {
          c = col(v).match(/\d+/g).map(Number);
          cache.set(v, c);
        }
        img.data.set([c[0], c[1], c[2], 255], i * 4);
      }
      octx.putImageData(img, 0, 0);
      const ctx = hidpi(posCv, w, w);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, 0, 0, w, w);
    }
    posCv.addEventListener("pointermove", (e) => {
      const r = posCv.getBoundingClientRect();
      const j = Math.floor(((e.clientX - r.left) / r.width) * N7), i = Math.floor(((e.clientY - r.top) / r.height) * N7);
      if (i < 0 || j < 0 || i >= N7 || j >= N7) return;
      $("posRead").textContent = `Positions ${i} and ${j}: cosine ${sim[i * N7 + j].toFixed(2)}`;
    });
    posCv.addEventListener("pointerleave", () => ($("posRead").textContent = "Point at the map"));
    const byd = PS.by_distance;
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    const near = mean(byd.slice(2, 17)), far = mean(byd.slice(128));
    const cross = byd.findIndex((v, i) => i > 1 && mean(byd.slice(i, i + 8)) < 0);
    $("posCaption").textContent =
      `Adjacent positions are similar (${byd[1].toFixed(2)} at distance 1), but at distance 2 the similarity is already ${byd[2].toFixed(2)}. ` +
      `From there it declines slowly, from about ${near.toFixed(2)} at distances 2 to 16 to below zero around distance ${cross}, ` +
      `and averages ${far.toFixed(2)} beyond 128. The model learned a sharp notion of “next to”, and a coarse sense of near and far.`;
    function drawLag() {
      const svg = $("posLag");
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const l = 36, r = 8, t = 10, b = 42;
      const X = (i) => l + (i / (N7 - 1)) * (w - l - r);
      const lo = -0.4, hi = 1;
      const Y = (v) => t + (1 - (v - lo) / (hi - lo)) * (h - t - b);
      let s = "";
      for (const v of [-0.25, 0, 0.5, 1])
        s += `<line x1="${l}" x2="${w - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="${v === 0 ? 0.35 : 0.08}"/><text x="${l - 6}" y="${Y(v) + 4}" font-size="11" text-anchor="end" fill="currentColor" fill-opacity="0.6">${v}</text>`;
      for (const i of [0, 64, 128, 192, 255])
        s += `<text x="${X(i)}" y="${h - 24}" font-size="11" text-anchor="middle" fill="currentColor" fill-opacity="0.6">${i}</text>`;
      s += `<text x="${(l + w - r) / 2}" y="${h - 4}" font-size="11" text-anchor="middle" fill="currentColor" fill-opacity="0.6">distance between positions</text>`;
      s += `<polyline fill="none" stroke="var(--accent)" stroke-width="1.8" points="${byd.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")}"/>`;
      svg.innerHTML = s;
    }
    new ResizeObserver(() => {
      drawPos();
      drawLag();
    }).observe(posCv);

    // ---------- figure 8: residual stream by depth ----------
    function drawResid() {
      const svg = $("residChart");
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const RS = G.residual;
      const groups = RS.attn.map((_, l) => [`block ${l + 1}`, RS.stream[l], RS.attn[l], RS.mlp[l]]);
      groups.push(["output", RS.stream[L], null, null]);
      const l0 = 40, r0 = 10, t0 = 30, b0 = 30;
      const max = Math.ceil(Math.max(...RS.stream) * 5) / 5;
      const Y = (v) => t0 + (1 - v / max) * (h - t0 - b0);
      const gw = (w - l0 - r0) / groups.length;
      const bw = Math.min(16, gw / 4.2);
      let s = "";
      for (let v = 0; v <= max + 1e-9; v += 0.4)
        s += `<line x1="${l0}" x2="${w - r0}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="0.08"/><text x="${l0 - 6}" y="${Y(v) + 4}" font-size="11" text-anchor="end" fill="currentColor" fill-opacity="0.6">${v.toFixed(1)}</text>`;
      const kinds = [
        ["stream entering", "var(--accent)", 1],
        ["attention adds", "currentColor", 0.55],
        ["MLP adds", "currentColor", 0.25],
      ];
      groups.forEach(([name, ...vals], g) => {
        const cx = l0 + gw * (g + 0.5);
        vals.forEach((v, i) => {
          if (v == null) return;
          const x = cx + (i - 1) * (bw + 2) - bw / 2;
          s += `<rect x="${x}" y="${Y(v)}" width="${bw}" height="${Y(0) - Y(v)}" rx="2" fill="${kinds[i][1]}" fill-opacity="${kinds[i][2]}"><title>${name}, ${kinds[i][0]}: ${v.toFixed(3)}</title></rect>`;
        });
        s += `<text x="${cx}" y="${h - 10}" font-size="11" text-anchor="middle" fill="currentColor" fill-opacity="0.7">${name}</text>`;
      });
      let lx = l0;
      kinds.forEach(([name, c, a]) => {
        s += `<rect x="${lx}" y="6" width="10" height="10" rx="2" fill="${c}" fill-opacity="${a}"/><text x="${lx + 15}" y="15" font-size="12" fill="currentColor">${name}</text>`;
        lx += 30 + name.length * 6.6;
      });
      svg.innerHTML = s;
    }
    new ResizeObserver(drawResid).observe($("residChart"));

    // ---------- figure 9: LayerNorm on one vector ----------
    const LNd = G.layernorm;
    const xMax = Math.max(...LNd.x.flat().map(Math.abs)), yMax = Math.max(...LNd.y.flat().map(Math.abs));
    const stats = (v) => {
      const m = mean(v);
      return [m, Math.sqrt(mean(v.map((x) => (x - m) ** 2)))];
    };
    function strip(svg, v, lim) {
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const bw = w / v.length, mid = h / 2;
      let s = `<line x1="0" x2="${w}" y1="${mid}" y2="${mid}" stroke="currentColor" stroke-opacity="0.25"/>`;
      v.forEach((x, i) => {
        const bh = (Math.abs(x) / lim) * (h / 2 - 2);
        s += `<rect x="${(i * bw).toFixed(2)}" y="${(x >= 0 ? mid - bh : mid).toFixed(2)}" width="${Math.max(0.6, bw - 0.4).toFixed(2)}" height="${Math.max(0.5, bh).toFixed(2)}" fill="${x >= 0 ? "var(--accent)" : "var(--neg)"}"/>`;
      });
      svg.innerHTML = s;
    }
    function drawLN() {
      const i = +$("lnSlider").value;
      $("lnOut").textContent = i < L ? `block ${i + 1}` : "final";
      $("lnWhich").textContent = i < L ? `the first LayerNorm of block ${i + 1}` : "the final LayerNorm, before the output layer";
      const [mx, sx] = stats(LNd.x[i]), [my, sy] = stats(LNd.y[i]);
      $("lnBeforeLab").innerHTML = `Before: mean ${mx.toFixed(3)}, standard deviation <b>${sx.toFixed(3)}</b> <small>(axis ±${xMax.toFixed(1)} at every depth)</small>`;
      $("lnAfterLab").innerHTML = `After: mean ${my.toFixed(3)}, standard deviation <b>${sy.toFixed(3)}</b> <small>(axis ±${yMax.toFixed(1)})</small>`;
      strip($("lnBefore"), LNd.x[i], xMax);
      strip($("lnAfter"), LNd.y[i], yMax);
    }
    $("lnSlider").addEventListener("input", drawLN);
    new ResizeObserver(drawLN).observe($("lnBefore"));

    // ---------- figure 8: the network unrolled ----------
    let stackMode = "residual", stackSel = null;
    const modes = [
      ["residual", "Residual connections"],
      ["sequence", "Blocks in sequence"],
      ["heads", "Heads in parallel"],
    ];
    $("stackModes").innerHTML = modes.map(([id, name]) => `<button type="button" data-m="${id}">${name}</button>`).join("");
    $("stackModes").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      stackMode = b.dataset.m;
      stackSel = null;
      drawStack();
    });
    const modeText = {
      residual: "The highlighted line is the identity path: the stream passes every sublayer unchanged, and each ⊕ adds that sublayer's output to it. Twelve additions in all, two per block.",
      sequence: "Each block reads the stream left by the block before it, so the six blocks run one after another, each with its own weights. Attention then MLP inside a block is sequential too.",
      heads: "Inside each attention layer the six heads read the same input and run at the same time, each in its own 64-dimensional subspace; their outputs are concatenated. Select a head.",
    };
    function drawStack() {
      document.querySelectorAll("#stackModes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.m === stackMode)));
      const y0 = 214, s = [];
      s.push(`<defs><marker id="ah2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L10 5L0 10z" class="ahead"/></marker></defs>`);
      s.push(`<g class="sbox"><rect x="10" y="${y0 - 22}" width="78" height="44" rx="8"/><text class="at" x="49" y="${y0 - 2}">embed</text><text class="as" x="49" y="${y0 + 13}">tok + pos</text></g>`);
      s.push(`<g class="sbox"><rect x="892" y="${y0 - 22}" width="78" height="44" rx="8"/><text class="at" x="931" y="${y0 - 2}">LN, head</text><text class="as" x="931" y="${y0 + 13}">→ logits</text></g>`);
      s.push(`<path class="stream${stackMode === "residual" ? " hl" : ""}" d="M88 ${y0}H890" marker-end="url(#ah2)"/>`);
      for (let b = 0; b < L; b++) {
        const x0 = 104 + b * 130;
        const seq = stackMode === "sequence";
        s.push(`<rect class="bframe${seq ? " hl" : ""}" x="${x0}" y="22" width="118" height="${y0 + 26 - 22}" rx="10"/>`);
        s.push(`<text class="as" x="${x0 + 59}" y="${y0 + 44}">block ${b + 1}</text>`);
        if (seq && b < L - 1) s.push(`<text class="seqn" x="${x0 + 124}" y="40">→</text>`);
        // attention with its heads
        const ax = x0 + 8, aw = 56;
        s.push(`<rect class="sub" x="${ax}" y="40" width="${aw}" height="128" rx="7"/><text class="as" x="${ax + aw / 2}" y="56">attn</text>`);
        for (let h = 0; h < cfg.n_head; h++) {
          const on = stackSel && stackSel[0] === b && stackSel[1] === h;
          s.push(`<rect class="lane${stackMode === "heads" ? " hl" : ""}${on ? " on" : ""}" data-b="${b}" data-h="${h}" x="${ax + 5 + h * 8}" y="64" width="6" height="96" rx="2"><title>Block ${b + 1}, head ${h + 1}</title></rect>`);
        }
        // MLP
        const mx = x0 + 72;
        s.push(`<rect class="sub" x="${mx}" y="72" width="40" height="96" rx="7"/><text class="as" x="${mx + 20}" y="124">MLP</text>`);
        // branches: off the stream, up into the sublayer, down to the plus
        const res = stackMode === "residual" ? " hl" : "";
        s.push(`<path class="br" d="M${ax + 14} ${y0}V170"/><path class="br" d="M${ax + 42} 170V${y0 - 9}" marker-end="url(#ah2)"/>`);
        s.push(`<path class="br" d="M${mx + 8} ${y0}V170"/><path class="br" d="M${mx + 30} 170V${y0 - 9}" marker-end="url(#ah2)"/>`);
        for (const px of [ax + 42, mx + 30]) s.push(`<g class="plus${res}"><circle cx="${px}" cy="${y0}" r="8"/><path d="M${px - 4} ${y0}h8M${px} ${y0 - 4}v8"/></g>`);
      }
      $("stackSvg").innerHTML = s.join("");
      if (stackSel) {
        const [b, h] = stackSel, st = G.head_stats[b][h];
        $("stackInfo").textContent =
          `Block ${b + 1}, head ${h + 1}: reads the same input as the other five heads of its layer. In the trained model, on validation text, it puts ` +
          `${pct(st.prev)}% of its weight on the previous character and looks back ${st.distance.toFixed(1)} characters on average.`;
      } else $("stackInfo").textContent = modeText[stackMode];
    }
    $("stackSvg").addEventListener("click", (e) => {
      const lane = e.target.closest(".lane");
      if (!lane) return;
      stackMode = "heads";
      stackSel = [+lane.dataset.b, +lane.dataset.h];
      drawStack();
    });
    drawStack();

    // ---------- figures 9 and 10: the residual ablation ----------
    const RES = "var(--accent)", NORES = "var(--neg)";
    const axisText = (x, y, t, anchor = "middle", op = 0.6) => `<text x="${x}" y="${y}" font-size="11" text-anchor="${anchor}" fill="currentColor" fill-opacity="${op}">${t}</text>`;
    function legend(x, y) {
      return `<rect x="${x}" y="${y - 9}" width="10" height="10" rx="2" fill="${RES}"/>${axisText(x + 15, y, "with residual connections", "start", 0.85)}` +
        `<rect x="${x + 180}" y="${y - 9}" width="10" height="10" rx="2" fill="${NORES}"/>${axisText(x + 195, y, "without", "start", 0.85)}`;
    }
    function drawAblate() {
      const svg = $("ablateBars");
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const l = 40, r = 10, t = 26, b = 30, ymax = 4;
      const Y = (v) => t + (1 - v / ymax) * (h - t - b);
      let s = legend(l, 12);
      for (let v = 0; v <= ymax; v += 1) s += `<line x1="${l}" x2="${w - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="0.08"/>` + axisText(l - 6, Y(v) + 4, v.toFixed(1), "end");
      const depths = [1, 2, 6], gw = (w - l - r) / depths.length, bw = Math.min(46, gw / 3.2);
      depths.forEach((d, i) => {
        const cx = l + gw * (i + 0.5);
        [["res", RES, -1], ["nores", NORES, 1]].forEach(([key, col, side]) => {
          const cell = RR[`${d}-${key}`], v = cell.val, x = cx + side * (bw / 2 + 2) - bw / 2;
          const vals = cell.seeds.map((r) => r.val), spread = Math.max(...vals) - Math.min(...vals);
          const title = `${d} block${d > 1 ? "s" : ""}, ${key === "res" ? "with" : "without"} residual connections: ` + cell.seeds.map((r) => `seed ${r.seed} ${r.val.toFixed(3)}`).join(", ");
          s += `<rect x="${x}" y="${Y(v)}" width="${bw}" height="${Y(0) - Y(v)}" rx="3" fill="${col}" fill-opacity="${spread > 0.05 ? 0.45 : 1}"><title>${title}</title></rect>`;
          cell.seeds.forEach((r, j) => (s += `<circle cx="${x + bw / 2 + (cell.seeds.length > 1 ? (j - 0.5) * 10 : 0)}" cy="${Y(r.val)}" r="3.6" fill="var(--bg)" stroke="currentColor" stroke-width="1.5"><title>seed ${r.seed}: ${r.val.toFixed(3)}</title></circle>`));
          const label = spread > 0.05 ? vals.map((u) => u.toFixed(2)).join(" / ") : v.toFixed(2);
          s += `<text x="${x + bw / 2}" y="${Y(Math.max(...vals)) - 8}" font-size="11" text-anchor="middle" fill="currentColor">${label}</text>`;
        });
        s += axisText(cx, h - 10, `${d} block${d > 1 ? "s" : ""}`, "middle", 0.8);
      });
      for (const [v, name] of [[D.baselines.unigram_val, "unigram"], [D.learned.val_loss, "bigram"]])
        s += `<line x1="${l}" x2="${w - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="0.4" stroke-dasharray="4 4"/>` + axisText(l + 4, Y(v) - 4, name, "start", 0.6);
      svg.innerHTML = s;
    }
    let curveDepth = 2;
    $("depthModes").innerHTML = [1, 2, 6].map((d) => `<button type="button" data-d="${d}">${d} block${d > 1 ? "s" : ""}</button>`).join("");
    $("depthModes").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      curveDepth = +b.dataset.d;
      drawAblateCurve();
    });
    function drawAblateCurve() {
      document.querySelectorAll("#depthModes button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.d === curveDepth)));
      const svg = $("ablateCurve");
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const series = ["res", "nores"].flatMap((key) =>
        RR[`${curveDepth}-${key}`].seeds.map((r, j) => [runs[r.run], key === "res" ? RES : NORES, j ? "5 4" : "", r.seed]).filter((x) => x[0])
      );
      if (!series.length) return;
      const l = 40, r = 22, t = 26, b = 30, ymin = 1, ymax = 4.5, xmax = Math.max(...series[0][0].eval.step);
      const X = (v) => l + (v / xmax) * (w - l - r), Y = (v) => t + (1 - (v - ymin) / (ymax - ymin)) * (h - t - b);
      let s = legend(l, 12);
      for (let v = 1; v <= 4.5; v += 0.5) s += `<line x1="${l}" x2="${w - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="0.08"/>` + axisText(l - 6, Y(v) + 4, v.toFixed(1), "end");
      for (let v = 0; v <= xmax; v += 500) s += axisText(X(v), h - 10, fmt(v));
      for (const [v, name] of [[D.baselines.unigram_val, "unigram"], [D.learned.val_loss, "bigram"]])
        s += `<line x1="${l}" x2="${w - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="0.4" stroke-dasharray="4 4"/>` + axisText(w - r, Y(v) - 4, name, "end", 0.6);
      for (const [run, col, dash, seed] of series) {
        s += `<polyline fill="none" stroke="${col}" stroke-width="2.2" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${run.eval.step.map((x, i) => `${X(x).toFixed(1)},${Y(run.eval.val_loss[i]).toFixed(1)}`).join(" ")}"><title>seed ${seed}</title></polyline>`;
        run.eval.step.forEach((x, i) => (s += `<circle cx="${X(x)}" cy="${Y(run.eval.val_loss[i])}" r="2.6" fill="${col}"/>`));
      }
      s += axisText(w - r, t + 14, "solid: seed 0 · dashed: seed 1", "end", 0.6);
      svg.innerHTML = s;
    }
    let gradMode = "init";
    $("gradModes").innerHTML = [["init", "At initialisation"], ["trained", "After training"]]
      .map(([id, name]) => `<button type="button" data-g="${id}">${name}</button>`)
      .join("");
    $("gradModes").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      gradMode = b.dataset.g;
      drawGrad();
    });
    function drawSpread() {
      const svg = $("spreadChart");
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const l = 40, r = 10, t = 26, b = 30;
      const X = (i) => l + (i / (L - 1)) * (w - l - r - 70), Y = (v) => t + (1 - v) * (h - t - b);
      let s = legend(l, 12);
      for (let v = 0; v <= 1.001; v += 0.25) s += `<line x1="${l}" x2="${w - r - 70}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="0.08"/>` + axisText(l - 6, Y(v) + 4, v.toFixed(2), "end");
      for (let i = 0; i < L; i++) s += axisText(X(i), h - 10, w < 520 ? `${i + 1}` : `block ${i + 1}`);
      if (w < 520) s += axisText(w - r, h - 10, "block", "end", 0.5);
      const series = [
        [PR.res.init.spread, RES, "6 3", "init"],
        [PR.res.trained.spread, RES, "", "trained"],
        [PR.nores.init.spread, NORES, "6 3", "init"],
        [PR.nores.trained.spread, NORES, "", "trained"],
      ];
      for (const [v, col, dash, name] of series) {
        s += `<polyline fill="none" stroke="${col}" stroke-width="2.2" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${v.map((y, i) => `${X(i).toFixed(1)},${Y(y).toFixed(1)}`).join(" ")}"/>`;
        v.forEach((y, i) => (s += `<circle cx="${X(i)}" cy="${Y(y)}" r="2.6" fill="${col}"/>`));
        s += `<text x="${X(L - 1) + 8}" y="${Y(v.at(-1)) + 4}" font-size="11" fill="${col}">${name}</text>`;
      }
      svg.innerHTML = s;
    }
    function drawGrad() {
      document.querySelectorAll("#gradModes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.g === gradMode)));
      const svg = $("gradChart");
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const a = PR.res[gradMode].grad, z = PR.nores[gradMode].grad;
      const max = Math.max(...a, ...z) * 1.15;
      const l = 40, r = 10, t = 26, b = 30;
      const Y = (v) => t + (1 - v / max) * (h - t - b);
      let s = legend(l, 12);
      const raw = max / 4, mag = 10 ** Math.floor(Math.log10(raw));
      const stepV = [1, 2, 5, 10].map((m) => m * mag).find((v) => v >= raw);
      for (let v = 0; v <= max; v += stepV)
        s += `<line x1="${l}" x2="${w - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="0.08"/>` + axisText(l - 6, Y(v) + 4, stepV < 1 ? v.toFixed(1) : v.toFixed(0), "end");
      const gw = (w - l - r) / L, bw = Math.min(16, gw / 3);
      for (let i = 0; i < L; i++) {
        const cx = l + gw * (i + 0.5);
        [[a[i], RES, -1], [z[i], NORES, 1]].forEach(([v, col, side]) => {
          const x = cx + side * (bw / 2 + 1) - bw / 2;
          s += `<rect x="${x}" y="${Y(v)}" width="${bw}" height="${Math.max(0, Y(0) - Y(v))}" rx="2" fill="${col}"><title>${v.toPrecision(3)}</title></rect>`;
          if (v < max * 0.01) s += `<text x="${x + bw / 2}" y="${Y(0) - 4}" font-size="10" text-anchor="middle" fill="${col}">${v === 0 ? "0" : "≈0"}</text>`;
        });
        s += axisText(cx, h - 10, w < 520 ? `${i + 1}` : `block ${i + 1}`);
      }
      if (w < 520) s += axisText(w - r, h - 10, "block", "end", 0.5);
      svg.innerHTML = s;
    }
    const ablObs = new ResizeObserver(() => {
      drawAblate();
      drawAblateCurve();
      drawSpread();
      drawGrad();
    });
    ablObs.observe($("ablateBars"));
    ablObs.observe($("spreadChart"));

    // ---------- hyperparameters ----------
    const c = gptRun.config;
    const hp = [
      ["Model", `${c.n_layer} layers, ${c.n_head} heads of size ${c.n_embd / c.n_head}, width ${c.n_embd}, ${fmt(P.total)} parameters`],
      ["Context", `${c.block_size} characters`],
      ["Batch", `${c.batch_size} windows × ${c.block_size} characters = ${fmt(tokensPerStep)} predictions per step`],
      ["Steps", `${fmt(c.steps)}, about ${Math.round((c.steps * tokensPerStep) / nTrain)} passes over the training text`],
      ["Optimiser", `AdamW, β = (0.9, ${c.beta2}), weight decay ${c.weight_decay} on weight matrices only`],
      ["Learning rate", `${c.lr} after ${c.warmup_steps} warmup steps, cosine decay to ${c.lr / 10}`],
      ["Gradient clipping", `total norm ${c.grad_clip}`],
      ["Dropout", `${c.dropout} on embeddings, attention weights and sublayer outputs`],
      ["Precision", "bf16 autocast; the loss is computed in fp32"],
      ["Hardware and time", `One NVIDIA RTX 4080 SUPER, ${gptRun.final.elapsed_s.toFixed(0)} s including evaluation`],
    ];
    $("hp").innerHTML = hp.map(([a, b]) => `<tr><td>${a}</td><td>${esc(b)}</td></tr>`).join("");

    // ---------- figure 10: training curves ----------
    function drawCurve() {
      const svg = $("curve");
      const w = svg.clientWidth, h = svg.clientHeight;
      if (!w) return;
      const left = 44, right = w < 560 ? 12 : 150, topPad = 12, bottom = 54;
      const xmax = Math.max(...overRun.eval.step);
      const ymin = 0.4, ymax = 2.8;
      const X = (v) => left + (v / xmax) * (w - left - right);
      const Y = (v) => topPad + (1 - (Math.min(ymax, v) - ymin) / (ymax - ymin)) * (h - topPad - bottom);
      let s = "";
      for (let t = 0.5; t <= 2.75; t += 0.5)
        s += `<line x1="${left}" x2="${w - right}" y1="${Y(t)}" y2="${Y(t)}" stroke="currentColor" stroke-opacity="0.08"/><text x="${left - 8}" y="${Y(t) + 4}" font-size="12" text-anchor="end" fill="currentColor" fill-opacity="0.6">${t.toFixed(1)}</text>`;
      for (let t = 0; t <= xmax; t += 1000) {
        s += `<text x="${X(t)}" y="${h - 36}" font-size="12" text-anchor="middle" fill="currentColor" fill-opacity="0.6">${fmt(t)}</text>`;
        s += `<text x="${X(t)}" y="${h - 21}" font-size="11" text-anchor="middle" fill="currentColor" fill-opacity="0.45">${t ? `${Math.round((t * tokensPerStep) / nTrain)} passes` : ""}</text>`;
      }
      s += `<text x="${(left + w - right) / 2}" y="${h - 2}" font-size="12" text-anchor="middle" fill="currentColor" fill-opacity="0.6">training step</text>`;
      const bigram = D.learned.val_loss;
      s += `<line x1="${left}" x2="${w - right}" y1="${Y(bigram)}" y2="${Y(bigram)}" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="4 4"/>`;
      s += `<text x="${w - right + (right > 20 ? 8 : -4)}" y="${Y(bigram) - 6}" font-size="12" text-anchor="${right > 20 ? "start" : "end"}" fill="currentColor" fill-opacity="0.7">bigram</text>`;
      const line = (xs, ys, attrs) => {
        const pts = xs.map((x, i) => [x, ys[i]]).filter((p) => p[1] != null && p[0] > 0);
        return `<polyline points="${pts.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ")}" fill="none" ${attrs}/>`;
      };
      s += line(overRun.train.step, overRun.train.train_loss, `stroke="currentColor" stroke-opacity="0.25" stroke-width="1.2"`);
      s += line(gptRun.train.step, gptRun.train.train_loss, `stroke="var(--accent)" stroke-opacity="0.35" stroke-width="1.2"`);
      s += line(overRun.eval.step, overRun.eval.val_loss, `stroke="currentColor" stroke-opacity="0.6" stroke-width="2" stroke-dasharray="6 4"`);
      s += line(gptRun.eval.step, gptRun.eval.val_loss, `stroke="var(--accent)" stroke-width="2.5"`);
      gptRun.eval.step.forEach((x, i) => x > 0 && (s += `<circle cx="${X(x)}" cy="${Y(gptRun.eval.val_loss[i])}" r="3.2" fill="var(--accent)"/>`));
      const bx = evalSteps[bestI], by = evalVal[bestI];
      s += `<circle cx="${X(bx)}" cy="${Y(by)}" r="5" fill="none" stroke="currentColor" stroke-width="1.5"/>`;
      s += `<text x="${X(bx)}" y="${Y(by) + 22}" font-size="12" text-anchor="middle" fill="currentColor">lowest: ${by.toFixed(3)}</text>`;
      if (right > 20) {
        const lastO = overRun.eval.val_loss.at(-1), lastT = overRun.train.train_loss.filter((v) => v != null).at(-1);
        s += `<text x="${w - right + 8}" y="${Y(lastO) + 4}" font-size="12" fill="currentColor" fill-opacity="0.75">validation, 5,000</text>`;
        s += `<text x="${w - right + 8}" y="${Y(lastT) + 4}" font-size="12" fill="currentColor" fill-opacity="0.55">training, 5,000</text>`;
        s += `<text x="${X(2000) + 8}" y="${Y(gptRun.eval.val_loss.at(-1)) + 18}" font-size="12" fill="var(--accent)" font-weight="600">validation, 2,000</text>`;
      }
      s += `<text x="${left + 6}" y="${topPad + 12}" font-size="11" fill="currentColor" fill-opacity="0.5">both runs start at 4.25, above the chart</text>`;
      svg.innerHTML = s;
    }
    new ResizeObserver(drawCurve).observe($("curve"));

    // ---------- results ----------
    const resRows = [
      ["Bigram", 4225, D.learned.train_loss, D.learned.val_loss, bigramRun?.final.elapsed_s],
      ["Transformer, 5,000 steps", P.total, G.overfit.train, G.overfit.val, overRun.final.elapsed_s],
      ["Transformer, 2,000 steps", P.total, G.loss.train, G.loss.val, gptRun.final.elapsed_s, true],
    ];
    $("results-table").innerHTML =
      `<thead><tr><th>Model</th><th>Parameters</th><th>Train loss</th><th>Val loss</th><th>Val bits per byte</th><th>Time</th></tr></thead><tbody>` +
      resRows
        .map(
          ([name, n, tr, va, t, hl]) =>
            `<tr${hl ? ' class="hl"' : ""}><td>${name}</td><td>${fmt(n)}</td><td>${tr.toFixed(3)}</td><td>${va.toFixed(3)}</td><td>${(va / LN2).toFixed(3)}</td><td>${t ? `${Math.round(t)} s` : ""}</td></tr>`
        )
        .join("") +
      `</tbody>`;
    $("sampleBigram").textContent = (bigramRun?.sample ?? "").trim();
    $("sampleGpt").textContent = (gptRun.sample ?? "").trim();

    onTheme(() => {
      drawStep();
      drawThumbs();
      drawPassage();
      drawPos();
    });
  }

  Promise.all(["data/transformer.json", "data/runs.json", "data/shakespeare.json"].map((u) => fetch(u).then((r) => r.json())))
    .then(([G, R, D]) => start(G, R, D))
    .catch(loadFailed);
}
