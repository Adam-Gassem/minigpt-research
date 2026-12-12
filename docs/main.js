{
  // ---------- helpers ----------
  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const fmt = (v) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2));
  const fmtTok = (v) =>
    v >= 1e9 ? `${(v / 1e9).toFixed(1)}B` : v >= 1e6 ? `${(v / 1e6).toFixed(v >= 1e7 ? 0 : 1)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(0)}k` : `${v}`;
  const press = (btns, on) => btns.forEach((b) => b.setAttribute("aria-pressed", String(b === on)));

  // Seeded random numbers, so "new random draw" is reproducible within a visit.
  const rng = (seed) => {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  const gauss = (r) => {
    let u = 0;
    while (!u) u = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
  };

  // ---------- 4x4 matrix maths (the same operations as the model code) ----------
  const N = 4;
  const eye = () => Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => +(i === j)));
  const randn = (r) => Array.from({ length: N }, () => Array.from({ length: N }, () => gauss(r)));
  const mul = (A, B) => A.map((row) => B[0].map((_, j) => row.reduce((s, a, k) => s + a * B[k][j], 0)));
  const mv = (A, x) => A.map((row) => row.reduce((s, a, k) => s + a * x[k], 0));
  const add = (A, B, b = 1) => A.map((row, i) => row.map((v, j) => v + b * B[i][j]));
  const scale = (A, s) => A.map((row) => row.map((v) => v * s));
  const sinkhorn = (T, iters) => {
    let M = T.map((r) => r.map(Math.exp));
    for (let t = 0; t < iters; t++) {
      const cs = M[0].map((_, j) => M.reduce((s, r) => s + r[j], 0));
      M = M.map((r) => r.map((v, j) => v / cs[j]));
      M = M.map((r) => {
        const s = r.reduce((a, b) => a + b, 0);
        return r.map((v) => v / s);
      });
    }
    return M;
  };
  const rowAmax = (P) => Math.max(...P.map((r) => r.reduce((s, v) => s + Math.abs(v), 0)));
  const colAmax = (P) => Math.max(...P[0].map((_, j) => P.reduce((s, r) => s + Math.abs(r[j]), 0)));

  const mixHex = (a, b, t) => {
    const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
    const A = p(a), B = p(b);
    return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(",")})`;
  };

  // ---------- hero: residual stream simulation ----------
  const hero = { v: "hc", L: 24, seed: 1 };
  const heroText = {
    res: "Standard residual: one stream and an identity path, so the gain is exactly 1.",
    hc: "Hyper-connections: 4 streams, mixed by unconstrained matrices at every layer.",
    mhc: "mHC: the same 4 streams and the same random draw, each matrix projected to be doubly stochastic.",
  };

  function simulate() {
    const r = rng(hero.seed * 7919);
    let x = [1, 1, 1, 1];
    let P = eye();
    const mats = [], mags = [x.map(Math.abs)];
    for (let l = 0; l < hero.L; l++) {
      const G = randn(r);
      const H = hero.v === "hc" ? add(eye(), G, 0.2) : hero.v === "mhc" ? sinkhorn(add(scale(eye(), 3), G, 0.5), 20) : eye();
      mats.push(H);
      x = mv(H, x);
      P = mul(H, P);
      mags.push(x.map(Math.abs));
    }
    return { mats, mags, fwd: rowAmax(P), bwd: colAmax(P) };
  }

  function drawLanes() {
    const svg = $("lanes");
    const w = svg.clientWidth, h = svg.clientHeight;
    if (!w) return;
    const { mats, mags, fwd, bwd } = simulate();
    const narrow = w < 520;
    const left = narrow ? 18 : 74, right = narrow ? 44 : 64, top = 10, bottom = 28;
    const L = hero.L;
    const X = (l) => left + (l * (w - left - right)) / L;
    const lanes = hero.v === "res" ? [0] : [0, 1, 2, 3];
    const Y = (i) => top + ((hero.v === "res" ? 1.5 : i) + 0.5) * ((h - top - bottom) / N);
    const width = (m) => Math.max(1, Math.min(26, 4 * Math.sqrt(m)));
    const colour = (m) => mixHex("#f4eeea", "#ff4a1c", Math.min(1, Math.abs(Math.log(Math.max(m, 1e-6))) / Math.log(6)));
    let s = "";
    if (hero.v !== "res") {
      for (let l = 0; l < L; l++)
        for (let i = 0; i < N; i++)
          for (let j = 0; j < N; j++) {
            if (i === j) continue;
            const o = Math.min(0.55, Math.abs(mats[l][i][j]) * 2.2);
            if (o < 0.04) continue;
            s += `<line x1="${X(l)}" y1="${Y(j)}" x2="${X(l + 1)}" y2="${Y(i)}" stroke="#a99f98" stroke-opacity="${o.toFixed(2)}" stroke-width="1"/>`;
          }
    }
    for (const i of lanes)
      for (let l = 0; l < L; l++) {
        const m = mags[l + 1][i];
        s += `<line x1="${X(l)}" y1="${Y(i)}" x2="${X(l + 1)}" y2="${Y(i)}" stroke="${colour(m)}" stroke-width="${width(m).toFixed(1)}" stroke-linecap="round"/>`;
      }
    for (const i of lanes) {
      if (!narrow) s += `<text x="0" y="${Y(i) + 5}" fill="#a99f98" font-size="13">${hero.v === "res" ? "stream" : `stream ${i + 1}`}</text>`;
      s += `<text x="${w}" y="${Y(i) + 5}" fill="#f4eeea" font-size="13" text-anchor="end">${fmt(mags[L][i])}×</text>`;
    }
    s += `<text x="${left}" y="${h - 6}" fill="#a99f98" font-size="13">input</text>`;
    s += `<text x="${w - right}" y="${h - 6}" fill="#a99f98" font-size="13" text-anchor="end">after layer ${L}</text>`;
    s += `<rect class="sweep" x="${left}" y="${top}" width="36" height="${h - top - bottom}" fill="#f4eeea" fill-opacity="0.06" style="--sw:${w - left - right - 36}px"/>`;
    svg.innerHTML = s;
    $("gain").textContent = `${fmt(fwd)}×`;
    $("gainSub").textContent =
      hero.v === "res" ? "Amax gain: the identity path never grows" : `Amax gain, forward ${fmt(fwd)} · backward ${fmt(bwd)} (1 is stable)`;
    $("stageSub").textContent = heroText[hero.v];
  }

  const vBtns = [$("v-res"), $("v-hc"), $("v-mhc")];
  vBtns.forEach((b) =>
    b.addEventListener("click", () => {
      hero.v = b.dataset.v;
      press(vBtns, b);
      drawLanes();
    })
  );
  $("depth").addEventListener("input", (e) => {
    hero.L = +e.target.value;
    $("depthOut").textContent = hero.L;
    drawLanes();
  });
  $("resample").addEventListener("click", () => {
    hero.seed += 1;
    drawLanes();
  });
  const lanesObserver = new ResizeObserver(drawLanes);
  lanesObserver.observe($("lanes"));

  // ---------- method: matching rules ----------
  const RULES = [
    ["Modern components", "The previous baseline row", "Tokens, about the same parameters", ""],
    ["HC and mHC", "Standard residual", "Tokens, parameters, depth (6 and 24 layers)", "Amax gain, residual norm per layer, gradient spikes, memory"],
    ["Mixture of experts", "Dense with the same active parameters, and dense with the same total parameters", "Tokens, and compute per token for the first", "Expert load balance, tokens per second"],
    ["Looped transformer", "Unlooped with the same parameters, and deeper with the same compute", "Tokens", "Bits per byte against the number of loops"],
    ["H-Net", "The BPE baseline", "Training bytes, about the same compute", "Learned chunk length, throughput"],
  ];
  const ruleHeads = ["Technique", "Compared against", "Held equal", "Also measured"];
  $("rules").innerHTML = RULES.map(
    (r) => `<tr>${r.map((c, i) => `<td${i ? "" : ' class="name"'} data-l="${ruleHeads[i]}">${esc(c)}</td>`).join("")}</tr>`
  ).join("");

  // ---------- techniques: modern components ----------
  const COMPONENTS = [
    { what: "GPT-2 style baseline", why: "Learned positions, LayerNorm, GELU MLP", base: true },
    { what: "+ RoPE", why: "Rotary position embeddings: relative position inside attention" },
    { what: "+ RMSNorm", why: "Normalise by scale only, no mean subtraction" },
    { what: "+ SwiGLU", why: "Gated MLP with a SiLU gate" },
  ];
  const drawComponents = (results = {}) => {
    $("compSteps").innerHTML = COMPONENTS.map(
      (c, i) => `<li class="${c.base ? "base" : ""}"><span class="dot">${i ? "+" : "B"}</span>
        <span class="what">${esc(c.what)}<span class="why">${esc(c.why)}</span></span>
        <span class="val">${results[i] ? `${results[i].toFixed(3)} bpb` : "Phase 2"}</span></li>`
    ).join("");
  };
  drawComponents();

  // ---------- techniques: Sinkhorn ----------
  const sk = { seed: 3, t: 0 };
  function drawSinkhorn() {
    const r = rng(sk.seed * 104729);
    const T = add(scale(eye(), 1.2), randn(r), 0.9);
    const M = sinkhorn(T, sk.t);
    const max = Math.max(...M.flat());
    const rows = M.map((row) => row.reduce((a, b) => a + b, 0));
    const cols = M[0].map((_, j) => M.reduce((s, row) => s + row[j], 0));
    const err = Math.max(...rows.concat(cols).map((v) => Math.abs(v - 1)));
    const sum = (v) => `<div class="s${Math.abs(v - 1) < 1e-3 ? " ok" : ""}">Σ ${v.toFixed(2)}</div>`;
    let s = "";
    M.forEach((row, i) => {
      row.forEach((v) => {
        s += `<div class="c" style="background:color-mix(in srgb, var(--red) ${Math.round((v / max) * 85)}%, transparent)">${v.toFixed(2)}</div>`;
      });
      s += sum(rows[i]);
    });
    cols.forEach((v) => (s += sum(v)));
    s += `<div class="s"></div>`;
    $("skGrid").innerHTML = s;
    $("skOut").textContent = sk.t;
    $("skNote").textContent =
      sk.t === 0
        ? "Iteration 0 is just exp(H̃): every entry is positive, but the row and column sums are arbitrary."
        : err < 1e-3
          ? `Doubly stochastic: every row and column sum is within ${err.toExponential(0)} of 1. The paper uses 20 iterations.`
          : `Each iteration normalises the columns, then the rows. Largest sum error: ${err.toFixed(3)}.`;
  }
  $("skIter").addEventListener("input", (e) => {
    sk.t = +e.target.value;
    drawSinkhorn();
  });
  $("skNew").addEventListener("click", () => {
    sk.seed += 1;
    drawSinkhorn();
  });
  drawSinkhorn();

  // ---------- techniques: mixture of experts ----------
  const SENTENCES = [
    "Each token picks two experts from the eight",
    "Small models make cheap tests of big ideas",
    "The router learns which expert suits each token",
  ];
  const moe = { balanced: true, seed: 0 };
  function drawMoe() {
    const svg = $("moe");
    const w = svg.clientWidth, h = svg.clientHeight;
    if (!w) return;
    const words = SENTENCES[moe.seed % SENTENCES.length].split(" ");
    const E = 8, r = rng(moe.seed * 31 + (moe.balanced ? 1 : 2));
    const bias = [2.4, 1.8, 0.4, 0, 0, 0, 0, 0];
    const load = Array(E).fill(0);
    const routes = words.map(() => {
      const scores = Array.from({ length: E }, (_, e) => gauss(r) + (moe.balanced ? 0 : bias[e]));
      const top = scores.map((v, e) => [v, e]).sort((a, b) => b[0] - a[0]).slice(0, 2).map((p) => p[1]);
      top.forEach((e) => load[e]++);
      return top;
    });
    const tx = (i) => ((i + 0.5) * w) / words.length;
    const ex = (e) => ((e + 0.5) * w) / E;
    const ty = 34, ey = 158, bw = Math.min(40, w / E - 8);
    const fs = w < 480 ? 11 : 13;
    let s = "";
    routes.forEach((top, i) =>
      top.forEach((e, k) => {
        s += `<path d="M${tx(i)},${ty + 8} C${tx(i)},${(ty + ey) / 2} ${ex(e)},${(ty + ey) / 2} ${ex(e)},${ey - 14}" fill="none" stroke="${k ? "currentColor" : "var(--red)"}" stroke-opacity="${k ? 0.35 : 0.95}" stroke-width="${k ? 1.2 : 2.4}"/>`;
      })
    );
    words.forEach((word, i) => (s += `<text x="${tx(i)}" y="${ty}" text-anchor="middle" font-size="${fs}" fill="currentColor">${esc(word)}</text>`));
    const maxLoad = Math.max(4, ...load);
    for (let e = 0; e < E; e++) {
      s += `<rect x="${ex(e) - bw / 2}" y="${ey - 14}" width="${bw}" height="28" rx="4" fill="none" stroke="currentColor"/>`;
      s += `<text x="${ex(e)}" y="${ey + 5}" text-anchor="middle" font-size="${fs}" fill="currentColor">E${e + 1}</text>`;
      const bh = (load[e] / maxLoad) * 64;
      s += `<rect x="${ex(e) - bw / 2}" y="${h - 18 - bh}" width="${bw}" height="${bh}" fill="${load[e] === Math.max(...load) ? "var(--red)" : "currentColor"}" fill-opacity="${load[e] === Math.max(...load) ? 1 : 0.35}"/>`;
      s += `<text x="${ex(e)}" y="${h - 4}" text-anchor="middle" font-size="12" fill="currentColor" fill-opacity="0.7">${load[e]}</text>`;
    }
    svg.innerHTML = s;
    const idle = load.filter((v) => !v).length;
    $("moeNote").textContent = `The busiest expert takes ${Math.max(...load)} of ${2 * words.length} assignments and ${idle} of ${E} experts get none. Red is each token's first choice. Router scores are random, for illustration.`;
  }
  const lbBtns = [$("lb-on"), $("lb-off")];
  lbBtns.forEach((b, i) =>
    b.addEventListener("click", () => {
      moe.balanced = i === 0;
      press(lbBtns, b);
      drawMoe();
    })
  );
  $("moeNew").addEventListener("click", () => {
    moe.seed += 1;
    drawMoe();
  });
  const moeObserver = new ResizeObserver(drawMoe);
  moeObserver.observe($("moe"));

  // ---------- techniques: looped transformer ----------
  function drawLoop() {
    const k = +$("loopK").value;
    $("loopOut").textContent = k;
    const shade = (i) => `color-mix(in srgb, var(--ink) ${30 + ((i * 37) % 60)}%, transparent)`;
    const row = (label, blocks) => `<div class="loopRow"><span class="lab">${label}</span><div class="blocks">${blocks}</div></div>`;
    const looped = Array.from({ length: 2 * k }, (_, i) => `<span class="blk" style="background:${i % 2 ? "color-mix(in srgb, var(--red) 60%, transparent)" : "var(--red)"}"></span>`).join("");
    const dense = Array.from({ length: 2 * k }, (_, i) => `<span class="blk" style="background:${shade(i)}"></span>`).join("");
    const small = Array.from({ length: 2 }, (_, i) => `<span class="blk" style="background:${shade(i)}"></span>`).join("");
    $("loop").innerHTML =
      row("Looped, shared weights", looped) + row("Deeper, same compute", dense) + row("Unlooped, same parameters", small);
    $("loopNote").textContent = `The looped model applies the same 2 blocks ${k} time${k > 1 ? "s" : ""}: ${2 * k} block applications from 2 blocks of parameters. Matching its compute without sharing takes ${2 * k} distinct blocks. Same colour means same weights.`;
  }
  $("loopK").addEventListener("input", drawLoop);
  drawLoop();

  // ---------- techniques: H-Net bytes ----------
  const BPE = ["The", " residual", " stream", " carries", " every", " layer", "'s", " signal", "."]; // tiktoken gpt2
  const CHUNKS = ["The ", "resid", "ual ", "stream ", "carr", "ies ", "every ", "layer", "'s ", "signal."];
  const TEXT = BPE.join("");
  function drawBytes(segs, label) {
    $("bytes").innerHTML = segs
      .map((seg, i) => `<span class="chunk${i % 2 ? "" : " hl"}">${[...seg].map((ch) => `<span>${ch === " " ? "·" : esc(ch)}</span>`).join("")}</span>`)
      .join("");
    const n = new TextEncoder().encode(TEXT).length;
    $("bytesNote").textContent = `${n} bytes become ${segs.length} ${label}, about ${(n / segs.length).toFixed(1)} bytes each.${
      label === "chunks" ? " These boundaries are an illustration, not the output of a trained H-Net." : " Tokens from the real GPT-2 tokenizer."
    }`;
  }
  const segBtns = [$("seg-bpe"), $("seg-hnet")];
  segBtns.forEach((b, i) =>
    b.addEventListener("click", () => {
      press(segBtns, b);
      i ? drawBytes(CHUNKS, "chunks") : drawBytes(BPE, "BPE tokens");
    })
  );
  drawBytes(BPE, "BPE tokens");

  // ---------- results ----------
  const STUDIES = [
    { id: "phase1", label: "Tiny Shakespeare", match: (r) => !r.config.study && r.config.dataset === "shakespeare",
      blurb: "Character-level runs that debug the model and the training loop. They are not part of the final comparison." },
    { id: "components", label: "Modern components", phase: 2 },
    { id: "residual", label: "HC and mHC", phase: 3 },
    { id: "moe", label: "Mixture of experts", phase: 4 },
    { id: "looped", label: "Looped", phase: 5 },
    { id: "hnet", label: "H-Net", phase: 6 },
  ];
  const METRICS = { val_bpb: "bits per byte", val_loss: "nats per token" };
  const res = { runs: [], exported: "", study: "phase1", metric: "val_bpb", phases: [] };

  const ticks = (a, b, n = 5) => {
    const span = b - a || 1;
    const mag = 10 ** Math.floor(Math.log10(span / n));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((st) => span / st <= n) || mag * 10;
    const out = [];
    for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-6; v += step) out.push(+v.toFixed(10));
    return out;
  };

  function drawChart() {
    const svg = $("chart");
    if (!svg) return;
    const w = svg.clientWidth, h = svg.clientHeight;
    if (!w) return;
    const runs = studyRuns().filter((r) => r.eval[res.metric].some((v) => v != null));
    if (!runs.length) {
      svg.innerHTML = "";
      return;
    }
    const best = bestRun(runs);
    const pts = runs.flatMap((r) => r.eval.tokens.map((x, i) => [x, r.eval[res.metric][i]]).filter((p) => p[1] != null));
    const xmax = Math.max(...pts.map((p) => p[0])) || 1;
    let ymin = Math.min(...pts.map((p) => p[1])), ymax = Math.max(...pts.map((p) => p[1]));
    const pad = (ymax - ymin) * 0.08 || 0.1;
    ymin -= pad;
    ymax += pad;
    const right = Math.min(170, w * 0.34), left = 46, top = 10, bottom = 44;
    const X = (v) => left + (v / xmax) * (w - left - right);
    const Y = (v) => top + (1 - (v - ymin) / (ymax - ymin)) * (h - top - bottom);
    let s = "";
    for (const t of ticks(ymin, ymax, 5)) {
      s += `<line x1="${left}" x2="${w - right}" y1="${Y(t)}" y2="${Y(t)}" stroke="currentColor" stroke-opacity="0.12"/>`;
      s += `<text x="${left - 8}" y="${Y(t) + 4}" text-anchor="end" font-size="12" fill="currentColor" fill-opacity="0.7">${t}</text>`;
    }
    for (const t of ticks(0, xmax, w < 480 ? 3 : 5))
      s += `<text x="${X(t)}" y="${h - 24}" text-anchor="middle" font-size="12" fill="currentColor" fill-opacity="0.7">${fmtTok(t)}</text>`;
    s += `<text x="${(left + w - right) / 2}" y="${h - 4}" text-anchor="middle" font-size="12" fill="currentColor" fill-opacity="0.7">training tokens</text>`;
    const labels = [];
    for (const r of [...runs].sort((a, b) => (a === best) - (b === best))) {
      const p = r.eval.tokens.map((x, i) => [x, r.eval[res.metric][i]]).filter((q) => q[1] != null);
      const isBest = r === best;
      s += `<polyline points="${p.map((q) => `${X(q[0]).toFixed(1)},${Y(q[1]).toFixed(1)}`).join(" ")}" fill="none" stroke="${isBest ? "var(--red)" : "currentColor"}" stroke-opacity="${isBest ? 1 : 0.4}" stroke-width="${isBest ? 2.6 : 1.6}"/>`;
      labels.push({ y: Y(p[p.length - 1][1]), x: X(p[p.length - 1][0]), name: r.name, best: isBest });
    }
    labels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 15);
    const maxChars = Math.floor((right - 12) / 7);
    for (const l of labels) {
      const name = l.name.length > maxChars ? `${l.name.slice(0, maxChars - 1)}…` : l.name;
      s += `<text x="${l.x + 8}" y="${l.y + 4}" font-size="12" fill="${l.best ? "var(--red-ink)" : "currentColor"}" font-weight="${l.best ? 600 : 400}">${esc(name)}</text>`;
    }
    svg.innerHTML = s;
  }

  const studyRuns = () => res.runs.filter(STUDIES.find((s) => s.id === res.study).match || ((r) => r.config.study === res.study));
  const finalOf = (r) => r.final[res.metric];
  const bestRun = (runs) => runs.filter((r) => finalOf(r) != null).sort((a, b) => finalOf(a) - finalOf(b))[0];

  function drawStudy() {
    const study = STUDIES.find((s) => s.id === res.study);
    $("tabs").innerHTML = STUDIES.map(
      (s) => `<button type="button" class="tab" role="tab" id="tab-${s.id}" aria-selected="${s.id === res.study}">${esc(s.label)}${s.phase ? `<span class="soon">Phase ${s.phase}</span>` : ""}</button>`
    ).join("");
    STUDIES.forEach((s) =>
      $(`tab-${s.id}`).addEventListener("click", () => {
        res.study = s.id;
        drawStudy();
      })
    );
    const runs = studyRuns();
    if (!runs.length) {
      const ph = res.phases.find((p) => p.n === study.phase);
      $("studyBody").innerHTML = `<div class="panel"><div class="empty"><strong>Not run yet</strong>${esc(ph ? ph.goal : "")} Results appear here once the Phase ${study.phase} runs are logged.</div></div>`;
      return;
    }
    const withMetric = runs.filter((r) => finalOf(r) != null).sort((a, b) => finalOf(a) - finalOf(b));
    const missing = runs.length - withMetric.length;
    const best = withMetric[0];
    const max = Math.max(...withMetric.map(finalOf));
    const bars = withMetric
      .map((r) => {
        const c = r.config;
        return `<div class="bar${r === best ? " best" : ""}"><span class="who">${esc(r.name)}<small>${esc(c.model)} · ${(c.n_params ?? 0).toLocaleString("en")} params · seed ${esc(c.seed)}</small></span>
          <span class="track"><span class="fill" style="display:block;width:${((finalOf(r) / max) * 100).toFixed(1)}%"></span></span>
          <span class="v">${finalOf(r).toFixed(3)}</span></div>`;
      })
      .join("");
    $("studyBody").innerHTML = `<div class="panel">
      <div class="panelhead"><h3>Final validation ${METRICS[res.metric]}, lower is better</h3>
        <div class="seg" role="group" aria-label="Metric">
          <button type="button" id="m-bpb" aria-pressed="${res.metric === "val_bpb"}">Bits per byte</button>
          <button type="button" id="m-loss" aria-pressed="${res.metric === "val_loss"}">Loss</button>
        </div></div>
      <p class="note">${esc(study.blurb || "")}</p>
      <div class="bars">${bars}</div>
      <svg id="chart" role="img" aria-label="Validation ${METRICS[res.metric]} against training tokens"></svg>
      ${missing ? `<p class="source">${missing} run${missing > 1 ? "s were" : " was"} logged before this metric was recorded and ${missing > 1 ? "are" : "is"} left out.</p>` : ""}
      <p class="source">Read from runs/&lt;name&gt;/metrics.csv and exported to docs/data/runs.json on ${esc(res.exported)}. Validation loss is averaged over random validation batches.</p>
      ${best && best.sample ? `<h3 style="margin-top:28px">Text sampled from ${esc(best.name)}</h3><pre class="sample">${esc(best.sample.trim())}</pre>` : ""}
    </div>`;
    $("m-bpb").addEventListener("click", () => ((res.metric = "val_bpb"), drawStudy()));
    $("m-loss").addEventListener("click", () => ((res.metric = "val_loss"), drawStudy()));
    chartObserver.disconnect();
    chartObserver.observe($("chart"));
  }
  const chartObserver = new ResizeObserver(drawChart);

  // ---------- progress ----------
  function drawProgress(selected) {
    const phases = res.phases;
    const active = phases.find((p) => p.status === "active") || phases[0];
    const sel = phases.find((p) => p.n === selected) || active;
    $("progressTitle").textContent = `Phase ${active.n} of ${phases.length - 1}: ${active.title}`;
    $("phases").innerHTML = phases
      .map((p) => `<li class="${p.status}"><button type="button" id="ph-${p.n}" aria-pressed="${p === sel}"><span class="pn">${p.n}</span><span class="pt">${esc(p.title)}</span></button></li>`)
      .join("");
    phases.forEach((p) => $(`ph-${p.n}`).addEventListener("click", () => drawProgress(p.n)));
    const tasks = sel.tasks.length
      ? `<ul class="tasks">${sel.tasks.map((t) => `<li class="${t.done ? "ok" : ""}"><span class="tick" aria-hidden="true"></span><span>${esc(t.t)}${t.done ? "" : ""}</span></li>`).join("")}</ul>`
      : `<p class="note">Tasks are listed when this phase starts.</p>`;
    const state = { done: "Done", active: "In progress", todo: "Not started" }[sel.status];
    $("phaseDetail").innerHTML = `<div class="detail"><div><h3>Phase ${sel.n}: ${esc(sel.title)}</h3><p>${esc(sel.goal)}</p><p class="note">${state}</p></div>${tasks}</div>`;
  }

  // ---------- hero facts ----------
  function drawFacts() {
    const scored = res.runs.filter((r) => r.final.val_bpb != null).sort((a, b) => a.final.val_bpb - b.final.val_bpb);
    const active = res.phases.find((p) => p.status === "active");
    const facts = [
      [String(res.runs.length), "training runs logged"],
      [scored.length ? scored[0].final.val_bpb.toFixed(2) : "–", "best validation bits per byte so far"],
      [active ? `${active.n} of ${res.phases.length - 1}` : "–", "current phase"],
      ["5", "techniques under study"],
    ];
    $("facts").innerHTML = facts.map(([n, l]) => `<div class="fact"><span class="n">${esc(n)}</span><span class="l">${esc(l)}</span></div>`).join("");
    if (scored.length) {
      const b = scored[0];
      $("resultsTitle").textContent = `Best so far: the ${b.config.model} model reaches ${b.final.val_bpb.toFixed(2)} bits per byte`;
    }
    $("resultsLede").textContent = "Every number here comes from the training logs. Pick a study to see its runs; later studies fill in as each phase finishes.";
  }

  // ---------- reproduce ----------
  const CMDS = [
    ["Set up (Python 3.12 and uv)", "git clone https://github.com/Adam-Gassem/minigpt-research\ncd minigpt-research\nuv sync"],
    ["Train the bigram baseline on Tiny Shakespeare", "uv run python -m minigpt.train --model bigram --run-name shakespeare-bigram-s0"],
    ["Run the tests", "uv run pytest"],
    ["Rebuild this page's data from your own runs", "uv run python -m minigpt.export_site\npython -m http.server -d docs"],
  ];
  $("cmds").innerHTML = CMDS.map(
    ([p, c], i) => `<div class="cmd"><p>${esc(p)}</p><div class="row"><pre><code>${esc(c)}</code></pre><button type="button" class="copy" id="copy-${i}">Copy</button></div></div>`
  ).join("");
  CMDS.forEach(([, c], i) =>
    $(`copy-${i}`).addEventListener("click", async (e) => {
      const b = e.currentTarget;
      try {
        await navigator.clipboard.writeText(c);
        b.textContent = "Copied";
      } catch {
        b.textContent = "Select and copy";
      }
      setTimeout(() => (b.textContent = "Copy"), 1600);
    })
  );

  // ---------- references ----------
  const REFS = [
    ["Hyper-Connections", "Zhu et al., 2024", "https://arxiv.org/abs/2409.19606"],
    ["mHC: Manifold-Constrained Hyper-Connections", "Xie et al., DeepSeek-AI, 2025", "https://arxiv.org/abs/2512.24880"],
    ["Outrageously Large Neural Networks (sparsely-gated MoE)", "Shazeer et al., 2017", "https://arxiv.org/abs/1701.06538"],
    ["Switch Transformers", "Fedus et al., 2021", "https://arxiv.org/abs/2101.03961"],
    ["Universal Transformers", "Dehghani et al., 2018", "https://arxiv.org/abs/1807.03819"],
    ["Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (H-Net)", "Hwang et al., 2025", "https://arxiv.org/abs/2507.07955"],
    ["RoFormer: rotary position embedding", "Su et al., 2021", "https://arxiv.org/abs/2104.09864"],
    ["Root Mean Square Layer Normalization", "Zhang and Sennrich, 2019", "https://arxiv.org/abs/1910.07467"],
    ["GLU Variants Improve Transformer", "Shazeer, 2020", "https://arxiv.org/abs/2002.05202"],
    ["nanoGPT", "Karpathy", "https://github.com/karpathy/nanoGPT"],
  ];
  $("refs").innerHTML = REFS.map(([t, a, u]) => `<li><a href="${u}">${esc(t)}</a> <span>${esc(a)}</span></li>`).join("");

  // ---------- data ----------
  Promise.all([fetch("data/runs.json").then((r) => r.json()), fetch("data/progress.json").then((r) => r.json())])
    .then(([runs, progress]) => {
      res.runs = runs.runs;
      res.exported = runs.exported;
      res.phases = progress.phases;
      drawFacts();
      drawStudy();
      drawProgress();
    })
    .catch(() => {
      $("resultsLede").textContent = "The training logs could not be loaded. Serve the docs folder over HTTP: python -m http.server -d docs";
    });
}
