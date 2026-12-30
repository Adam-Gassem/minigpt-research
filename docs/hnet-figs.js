// Part 8: explanatory figures (architecture, dynamic chunking, Mamba-2 block, SSD).
// The architecture figure uses the trained H-Net's real boundary probabilities.
{
  const { $, esc } = MG;
  const ACC = "var(--accent)", NEG = "var(--neg)", C3 = "var(--c3)";
  const T = (x, y, t, o = {}) =>
    `<text x="${x}" y="${y}" font-size="${o.size ?? 11}" text-anchor="${o.anchor ?? "middle"}" fill="${o.fill ?? "currentColor"}" fill-opacity="${o.op ?? 0.75}"${o.weight ? ` font-weight="${o.weight}"` : ""}${o.italic ? ' font-style="italic"' : ""}${o.mono ? ' font-family="var(--mono)"' : ""}>${t}</text>`;
  const R = (x, y, w, h, col, op = 0.15, rx = 6, sop = 0.7) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${col}" fill-opacity="${op}" stroke="${col}" stroke-opacity="${sop}"/>`;
  const L = (x1, y1, x2, y2, col = "currentColor", op = 0.35, o = {}) =>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-opacity="${op}" stroke-width="${o.w ?? 1}"${o.dash ? ` stroke-dasharray="${o.dash}"` : ""}${o.arrow ? ` marker-end="url(#${o.arrow})"` : ""}/>`;
  const marker = (id) =>
    `<defs><marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" fill-opacity="0.6"/></marker></defs>`;
  const show = (c) => (c === " " ? "␣" : esc(c));
  const fit = (svg, h) => { if (svg.style.height !== `${h}px`) svg.style.height = `${h}px`; };
  const watch = (el, fn) => new ResizeObserver(() => fn()).observe(el);

  // ---------- Figure 1: the architecture, with real boundary probabilities ----------
  let example = null;
  function drawArch() {
    const svg = $("hnetDiagram"), w = svg.clientWidth;
    if (!w) return;
    const narrow = w < 640, H = narrow ? 470 : 450;
    fit(svg, H);
    const left = narrow ? 10 : 118, right = 12;
    const text = example?.text ?? "The researchers found that the model learned";
    const probs = example?.p ?? [...text].map((c, i) => (i === 0 || text[i - 1] === " " ? 0.8 : 0.2));
    const n = Math.min(text.length, Math.floor((w - left - right) / (narrow ? 15 : 19)));
    const cell = (w - left - right) / n, X = (i) => left + (i + 0.5) * cell;
    const b = probs.slice(0, n).map((p, i) => i === 0 || p >= 0.5);
    const starts = b.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
    const y = narrow
      ? { pred: 22, dec: 44, add: 104, up: 120, zout: 186, main: 208, zin: 262, bar: 352, enc: 372, byte: 420 }
      : { pred: 22, dec: 42, add: 100, up: 116, zout: 180, main: 200, zin: 252, bar: 342, enc: 362, byte: 410 };
    let s = marker("ah-arch");
    const lab = (yy, t, sub = "") => (narrow ? "" : T(8, yy + 4, t, { anchor: "start", op: 0.85, size: 12, weight: 600 }) + (sub ? T(8, yy + 18, sub, { anchor: "start", op: 0.5, size: 10.5 }) : ""));
    // bytes and next-byte targets
    for (let i = 0; i < n; i++) {
      s += R(X(i) - cell * 0.43, y.byte - 13, cell * 0.86, 22, "currentColor", 0.04, 4, 0.25);
      s += T(X(i), y.byte + 3, show(text[i]), { mono: true, op: 0.9, size: narrow ? 10 : 12 });
      if (i + 1 < text.length) s += T(X(i), y.pred + 4, show(text[i + 1]), { mono: true, op: 0.55, size: narrow ? 9.5 : 11 });
    }
    s += lab(y.byte, "bytes") + lab(y.pred, "next byte");
    // encoder
    const bw = cell * n;
    s += R(left - 4, y.enc - 6, bw + 8, 30, ACC, 0.14, 7);
    s += T(left + bw / 2, y.enc + 13, "encoder ℰ: 4 Mamba-2 layers, width 256, reads every byte", { op: 0.85, size: narrow ? 10 : 11.5 });
    s += lab(y.enc + 8, "encoder");
    // router: real boundary probabilities
    const bh = 70;
    s += L(left, y.bar - bh * 0.5, left + bw, y.bar - bh * 0.5, "currentColor", 0.45, { dash: "4 3" });
    s += T(left + bw + 2, y.bar - bh * 0.5 - 4, "0.5", { anchor: "end", op: 0.55, size: 10 });
    for (let i = 0; i < n; i++) {
      const hgt = Math.max(1.5, probs[i] * bh);
      s += `<rect x="${X(i) - cell * 0.3}" y="${y.bar - hgt}" width="${cell * 0.6}" height="${hgt}" rx="1.5" fill="${b[i] ? NEG : "currentColor"}" fill-opacity="${b[i] ? 0.85 : 0.22}"/>`;
    }
    s += lab(y.bar - 50, "router", "real p_t");
    // downsample: boundary bytes -> compressed chunk sequence
    const m = starts.length, cw = Math.min(cell * 2.2, (bw - 20) / m), c0 = left + (bw - cw * m) / 2, CX = (k) => c0 + (k + 0.5) * cw;
    starts.forEach((st, k) => {
      s += `<path d="M${X(st)},${y.bar - probs[st] * bh - 3} C${X(st)},${(y.bar + y.zin) / 2 - 10} ${CX(k)},${(y.bar + y.zin) / 2 + 10} ${CX(k)},${y.zin + 14}" fill="none" stroke="${NEG}" stroke-opacity="0.65" stroke-width="1.3"/>`;
      s += R(CX(k) - cw * 0.4, y.zin - 9, cw * 0.8, 20, NEG, 0.3, 4);
      s += R(CX(k) - cw * 0.4, y.zout - 9, cw * 0.8, 20, NEG, 0.5, 4);
    });
    s += lab(y.zin, "chunks", `${n} bytes → ${m} positions`);
    s += R(c0 - 6, y.main, cw * m + 12, 34, NEG, 0.12, 7);
    s += T(c0 + (cw * m) / 2, y.main + 21, narrow ? "main ℳ: 14 transformer blocks" : "main network ℳ: 14 transformer blocks, width 512, one position per chunk", { op: 0.85, size: narrow ? 10 : 11.5 });
    s += lab(y.main + 14, "main network");
    // dechunk: smooth, then copy each chunk's output to its bytes
    starts.forEach((st, k) => {
      const end = k + 1 < m ? starts[k + 1] : n;
      for (let i = st; i < end; i++) s += L(CX(k), y.zout - 10, X(i), y.add + 8, C3, 0.55);
    });
    s += lab(y.up + 22, "dechunk", "smooth, copy back, × STE(c)");
    // residual from the encoder, and the decoder
    const rx = narrow ? left - 6 : left - 14;
    s += `<path d="M${left - 4},${y.enc + 9} H${rx} V${y.add + 8} H${left - 2}" fill="none" stroke="${ACC}" stroke-opacity="0.6" stroke-dasharray="4 3" marker-end="url(#ah-arch)"/>`;
    s += T(left + bw, y.add - 6, "+ Linear(x̂): residual from the encoder (dashed)", { anchor: "end", op: 0.55, size: 10 });
    for (let i = 0; i < n; i++) s += R(X(i) - cell * 0.4, y.add, cell * 0.8, 16, C3, 0.28, 3, 0.6);
    s += R(left - 4, y.dec - 6, bw + 8, 30, C3, 0.14, 7);
    s += T(left + bw / 2, y.dec + 13, "decoder 𝒟: 4 Mamba-2 layers, predicts the next byte", { op: 0.85, size: narrow ? 10 : 11.5 });
    s += lab(y.dec + 8, "decoder");
    svg.innerHTML = s;
  }
  watch($("hnetDiagram"), drawArch);
  fetch("data/techniques.json").then((r) => r.json()).then((D) => {
    example = D.runs.find((r) => r.name === "fineweb-hnet-s0")?.boundaries?.example ?? null;
    drawArch();
  }).catch(() => {});

  // ---------- Figure 2: dynamic chunking, step by step (toy numbers) ----------
  const HUES = [[47, 91, 211], [212, 102, 28], [19, 138, 106], [150, 80, 190], [190, 150, 20], [30, 150, 180], [200, 60, 60], [120, 90, 50]];
  const dc = { p: [1, 0.08, 0.93, 0.1, 0.06, 0.12, 0.55, 0.2, 0.1, 0.07, 0.91, 0.15, 0.09], sel: 6 };
  const mix = (a, c, t) => a.map((v, i) => Math.round(t * v + (1 - t) * c[i]));
  const rgb = (c) => `rgb(${c.join(",")})`;
  function drawSteps() {
    const svg = $("dcDiagram"), w = svg.clientWidth;
    if (!w) return;
    const narrow = w < 640;
    fit(svg, narrow ? 510 : 420);
    const text = "a big cat sat";
    const p = dc.p;
    const b = p.map((v) => v >= 0.5);
    const starts = b.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
    const left = narrow ? 10 : 200, right = 14, n = text.length;
    const cell = Math.min(46, (w - left - right) / n), x0 = left, X = (i) => x0 + (i + 0.5) * cell;
    const rows = narrow ? [40, 175, 290, 395] : [40, 140, 240, 330];
    const head = (k, t, sub) => narrow
      ? T(10, rows[k] - 22, `${"①②③④"[k]} ${t}`, { anchor: "start", op: 0.9, size: 12, weight: 600 }) + T(10, rows[k] - 8, sub, { anchor: "start", op: 0.55, size: 10.5 })
      : T(10, rows[k] + 4, `${"①②③④"[k]} ${t}`, { anchor: "start", op: 0.9, size: 12.5, weight: 600 }) + T(26, rows[k] + 20, sub, { anchor: "start", op: 0.55, size: 10.5 });
    let s = "";
    // 1. route
    const bh = 48, by = rows[0] + (narrow ? 82 : 36);
    s += head(0, "route", "p_t = ½(1 − cos(q_t, k_t−1))");
    s += L(x0, by - bh / 2, x0 + cell * n, by - bh / 2, "currentColor", 0.4, { dash: "4 3" });
    for (let i = 0; i < n; i++) {
      if (i === dc.sel) s += `<rect x="${X(i) - cell / 2 + 1}" y="${by - bh - 6}" width="${cell - 2}" height="${bh + 26}" rx="4" fill="currentColor" fill-opacity="0.07" stroke="currentColor" stroke-opacity="0.35"/>`;
      s += `<rect x="${X(i) - cell * 0.28}" y="${by - p[i] * bh}" width="${cell * 0.56}" height="${p[i] * bh}" rx="1.5" fill="${b[i] ? NEG : "currentColor"}" fill-opacity="${b[i] ? 0.85 : 0.22}"/>`;
      if (i > 0) s += `<rect data-i="${i}" x="${X(i) - cell / 2}" y="${by - bh - 6}" width="${cell}" height="${bh + 26}" fill="transparent" style="cursor:pointer"/>`;
      s += T(X(i), by + 14, show(text[i]), { mono: true, op: 0.9, size: 12 });
      if (b[i] || p[i] > 0.3) s += T(X(i), by - p[i] * bh - 4, p[i].toFixed(2), { size: 9.5, op: 0.7 });
    }
    // 2. downsample
    const dy = rows[1] + (narrow ? 34 : 14);
    s += head(1, "downsample", "keep x̂_t where p_t ≥ 0.5");
    const ck = (k) => x0 + (k + 0.5) * cell * 1.6, cb = Math.min(32, cell * 1.35);
    starts.forEach((st, k) => {
      s += L(X(st), by + 20, ck(k), dy - 12, NEG, 0.45);
      s += R(ck(k) - cb / 2, dy - 10, cb, 22, rgb(HUES[k % HUES.length]), 0.85, 4, 1);
      s += T(ck(k), dy + 26, `P=${p[st].toFixed(2)}`, { size: 10, op: 0.7 });
    });
    s += narrow
      ? T(w - 8, rows[1] - 22, `${n} bytes → ${starts.length} chunks`, { anchor: "end", size: 10.5, op: 0.6 })
      : T(ck(starts.length - 1) + 30, dy + 5, `${n} bytes → ${starts.length} chunks for ℳ`, { anchor: "start", size: 11, op: 0.6 });
    // 3. smooth (on the main network's outputs; colours stand for vectors)
    const sy = rows[2] + (narrow ? 34 : 14);
    s += head(2, "smooth", "z̄_k = P_k ẑ_k + (1 − P_k) z̄_k−1");
    let prev = HUES[0];
    const smoothed = starts.map((st, k) => (prev = k === 0 ? HUES[0] : mix(HUES[k % HUES.length], prev, p[st])));
    starts.forEach((st, k) => {
      s += R(ck(k) - cb / 2, sy - 10, cb, 22, rgb(smoothed[k]), 0.9, 4, 1);
      if (k > 0 && p[st] < 0.9) s += T(ck(k), sy + 26, narrow ? `${Math.round((1 - p[st]) * 100)}%` : `${Math.round((1 - p[st]) * 100)}% previous`, { size: 9.5, op: 0.7 });
    });
    // 4. upsample
    const uy = rows[3] + (narrow ? 34 : 14);
    s += head(3, "upsample", "copy z̄ to each byte, × STE(c_t)");
    for (let i = 0; i < n; i++) {
      const k = starts.filter((st) => st <= i).length - 1, c = b[i] ? p[i] : 1 - p[i];
      s += L(ck(k), sy + 12, X(i), uy - 10, "currentColor", 0.18);
      s += R(X(i) - cell * 0.4, uy - 10, cell * 0.8, 22, rgb(smoothed[k]), 0.85, 3, 1);
      s += T(X(i), uy + 26, c.toFixed(2), { size: 9.5, op: 0.65 });
    }
    s += T(x0 + cell * n, uy + 42, "c_t: the router's confidence (forward value 1, gradient of c_t)", { anchor: "end", size: 10, op: 0.55 });
    svg.innerHTML = s;
    const out = $("dcOut"), sl = $("dcSlider");
    if (out) {
      out.textContent = p[dc.sel].toFixed(2);
      $("dcByte").textContent = `“${text[dc.sel] === " " ? "␣" : text[dc.sel]}”`;
      sl.value = p[dc.sel];
    }
  }
  watch($("dcDiagram"), drawSteps);
  $("dcDiagram").addEventListener("click", (e) => {
    const i = e.target.dataset && e.target.dataset.i;
    if (i == null) return;
    dc.sel = +i;
    drawSteps();
  });
  if ($("dcSlider")) $("dcSlider").addEventListener("input", (e) => { dc.p[dc.sel] = +e.target.value; drawSteps(); });

  // ---------- Figure 3: a Mamba-2 layer ----------
  function drawMamba() {
    const svg = $("mambaDiagram");
    if (svg.parentElement.clientWidth < 640) svg.style.minWidth = "700px";
    const w = svg.clientWidth;
    if (!w) return;
    const W = Math.max(w, 780), sc = w / W;
    fit(svg, Math.round(250 * sc));
    const hit = (key, x, y, bw, bh) =>
      (mambaSel === key ? `<rect x="${x - 3}" y="${y - 3}" width="${bw + 6}" height="${bh + 6}" rx="8" fill="none" stroke="var(--accent)" stroke-width="2"/>` : "") +
      `<rect data-part="${key}" x="${x}" y="${y}" width="${bw}" height="${bh}" fill="transparent" style="cursor:pointer"/>`;
    const bx = (x, y, bw, t, col = "currentColor", op = 0.06, sub = "", key = "") =>
      R(x, y - 15, bw, 30, col, op, 6, 0.55) + T(x + bw / 2, y + (sub ? -1 : 4), t, { op: 0.9, size: 11.5 }) + (sub ? T(x + bw / 2, y + 11, sub, { op: 0.55, size: 9.5 }) : "") + (key ? hit(key, x, y - 15, bw, 30) : "");
    const A = (x1, y1, x2, y2) => L(x1, y1, x2, y2, "currentColor", 0.5, { arrow: "ah-m" });
    const yT = 50, yM = 125, yB = 200;
    let s = marker("ah-m");
    s += T(14, yM + 4, "x", { anchor: "start", op: 0.9, size: 13, italic: true }) + A(26, yM, 52, yM);
    s += bx(54, yM, 72, "Linear", "currentColor", 0.06, "in_proj", "in");
    // three outputs of in_proj
    s += `<path d="M126,${yM} H146 V${yT} H560" fill="none" stroke="currentColor" stroke-opacity="0.5" marker-end="url(#ah-m)"/>` + T(200, yT - 6, "z (gate)", { op: 0.6, size: 10.5 });
    s += A(126, yM, 170, yM) + T(150, yM - 6, "x, B, C", { op: 0.6, size: 10 });
    s += `<path d="M146,${yM} V${yB} H294" fill="none" stroke="currentColor" stroke-opacity="0.5" marker-end="url(#ah-m)"/>` + T(200, yB - 6, "Δ", { op: 0.6, size: 11 });
    s += bx(172, yM, 74, "Conv1d", ACC, 0.1, "causal, k = 4", "conv") + A(246, yM, 264, yM);
    s += bx(266, yM, 50, "SiLU", ACC, 0.1, "", "conv") + A(316, yM, 350, yM);
    s += bx(296, yB, 110, "softplus", "currentColor", 0.06, "Δ = softplus(Δ + b)", "dt");
    s += `<path d="M406,${yB} H446 V${yM + 27}" fill="none" stroke="currentColor" stroke-opacity="0.5" marker-end="url(#ah-m)"/>`;
    s += R(352, yM - 26, 120, 52, NEG, 0.14, 8, 0.7) + T(412, yM - 7, "SSM (SSD scan)", { op: 0.95, size: 11.5, weight: 600 }) + T(412, yM + 8, "h ← e^{ΔA} h + Δ x Bᵀ", { op: 0.7, size: 10 }) + T(412, yM + 20, "y = h C + D x", { op: 0.7, size: 10 }) + hit("ssm", 352, yM - 26, 120, 52);
    s += A(472, yM, 548, yM);
    s += R(550, yM - 13, 26, 26, "currentColor", 0.05, 13, 0.6) + T(563, yM + 4, "×", { op: 0.9, size: 13 }) + hit("gate", 550, yM - 13, 26, 26);
    s += `<path d="M560,${yT} H563 V${yM - 14}" fill="none" stroke="currentColor" stroke-opacity="0.5" marker-end="url(#ah-m)"/>` + T(600, yT - 6, "SiLU(z)", { op: 0.6, size: 10 });
    s += A(576, yM, 596, yM) + bx(598, yM, 76, "RMSNorm", C3, 0.12, "gated norm", "gate") + A(674, yM, 690, yM);
    s += bx(692, yM, 70, "Linear", "currentColor", 0.06, "out_proj", "out") + A(762, yM, W - 4, yM);
    s += T(462, yB + 4, "A < 0 and D: learned per head", { anchor: "start", op: 0.55, size: 10 });
    s += T(14, yB + 40, "one head: state h of size 64 × 64; 8 heads per layer at width 256 (expand 2)", { anchor: "start", op: 0.5, size: 10 });
    svg.setAttribute("viewBox", `0 0 ${W} 250`);
    svg.setAttribute("preserveAspectRatio", "xMinYMin meet");
    svg.innerHTML = s;
    const info = $("mambaInfo");
    if (info) info.innerHTML = MAMBA_PARTS[mambaSel];
  }
  let mambaSel = "ssm";
  const MAMBA_PARTS = {
    in: "<b>in_proj</b>, one linear map from the byte's 256-dimensional vector to 1,160 numbers, split five ways: the gate <i>z</i> (512), the input <i>x</i> (512, eight heads of 64), the write vector <i>B</i> (64) and read vector <i>C</i> (64), shared by all heads, and one raw step size per head (8). Every quantity that decides what the layer remembers is computed from the current byte; this is what makes the scan <em>selective</em>.",
    conv: "<b>Conv1d + SiLU</b>, a causal depthwise convolution of width 4 over <i>x</i>, <i>B</i> and <i>C</i>: each channel mixes the current byte with the three before it. It gives the scan a little local context (enough to see a short n-gram) before anything is written to the state.",
    dt: "<b>Step size Δ</b>, one positive number per head and byte, softplus of the projection plus a learned bias. It plays two roles: the state decays by <i>e</i><sup>ΔA</sup> (A &lt; 0), and the new input is written with weight Δ. A large Δ means ‘forget and overwrite’, a small one ‘keep the state and barely note this byte’. Figure 4 shows its effect.",
    ssm: "<b>The selective scan.</b> Each head keeps a 64 × 64 state <i>h</i>. At every byte it decays, <i>h</i> ← <i>e</i><sup>ΔA</sup><i>h</i>, receives the outer product of the input with <i>B</i>, and is read with <i>C</i>: <i>y</i> = <i>hC</i> + <i>Dx</i>. The cost per byte is fixed, whatever the sequence length, unlike attention. SSD computes the same thing in chunks with matrix products (Figure 4).",
    gate: "<b>Gate and norm.</b> The scan's output is multiplied element-wise by SiLU(<i>z</i>), so the current byte can switch channels of the output on or off, then normalised by RMSNorm. The gate is the Mamba counterpart of the gating in SwiGLU.",
    out: "<b>out_proj</b>, a linear map from 512 back to the 256-dimensional residual stream. The layer is used as <i>x</i> + Mamba2(RMSNorm(<i>x</i>)), with no MLP after it.",
  };
  watch($("mambaDiagram"), drawMamba);
  $("mambaDiagram").addEventListener("click", (e) => {
    const k = e.target.dataset && e.target.dataset.part;
    if (!k) return;
    mambaSel = k;
    drawMamba();
  });

  // ---------- Figure 4: SSD, the matrix view ----------
  function drawSSD() {
    const svg = $("ssdDiagram"), w = svg.clientWidth;
    if (!w) return;
    const narrow = w < 660, N = 16, Q = ssd.Q;
    const side = narrow ? Math.min(w - 40, 260) : Math.min(260, (w - 120) / 2);
    fit(svg, narrow ? side * 2 + 150 : side + 90);
    const g = side / N;
    let s = "";
    // left: the semiseparable matrix, chunked
    const ox = narrow ? (w - side) / 2 : 30, oy = 40;
    s += T(ox + side / 2, 20, `y = M x, with M lower triangular (16 positions, chunks of ${Q})`, { op: 0.75, size: 11 });
    for (let t = 0; t < N; t++)
      for (let u = 0; u <= t; u++) {
        const diag = Math.floor(t / Q) === Math.floor(u / Q);
        s += `<rect x="${ox + u * g + 0.5}" y="${oy + t * g + 0.5}" width="${g - 1}" height="${g - 1}" fill="${diag ? ACC : NEG}" fill-opacity="${diag ? 0.55 : 0.18}"/>`;
      }
    for (let k = 1; k < N / Q; k++) s += L(ox, oy + k * Q * g, ox + side, oy + k * Q * g, "currentColor", 0.3) + L(ox + k * Q * g, oy, ox + k * Q * g, oy + side, "currentColor", 0.3);
    s += `<rect x="${ox}" y="${oy}" width="${side}" height="${side}" fill="none" stroke="currentColor" stroke-opacity="0.35"/>`;
    s += T(ox, oy + side + 18, "■", { anchor: "start", fill: ACC, op: 0.8, size: 12 }) + T(ox + 14, oy + side + 18, "inside a chunk: masked attention, exact", { anchor: "start", size: 10.5, op: 0.7 });
    s += T(ox, oy + side + 34, "■", { anchor: "start", fill: NEG, op: 0.5, size: 12 }) + T(ox + 14, oy + side + 34, "between chunks: through the state (rank ≤ state size)", { anchor: "start", size: 10.5, op: 0.7 });
    // right: decay mask exp(sum a) on a few bytes, with large steps at spaces (toy values)
    const text = "the cat sat on a ", n = text.length;
    const dt = [...text].map((c) => (c === " " ? ssd.space : 0.12));
    const g2 = side / n, ox2 = narrow ? (w - side) / 2 : ox + side + 70, oy2 = narrow ? oy + side + 80 : oy;
    s += T(ox2 + side / 2, oy2 - 20, "decay e^{Σa} with a large step Δ at each space", { op: 0.75, size: 11 });
    for (let t = 0; t < n; t++) {
      let acc = 0;
      for (let u = t; u >= 0; u--) {
        const v = Math.exp(-acc);
        s += `<rect x="${ox2 + u * g2 + 0.5}" y="${oy2 + t * g2 + 0.5}" width="${g2 - 1}" height="${g2 - 1}" fill="${ACC}" fill-opacity="${(0.05 + 0.85 * v).toFixed(3)}"/>`;
        acc += dt[u];
      }
      s += T(ox2 - 6, oy2 + (t + 0.5) * g2 + 3.5, show(text[t]), { anchor: "end", mono: true, size: 9.5, op: 0.7 });
      s += T(ox2 + (t + 0.5) * g2, oy2 + side + 13, show(text[t]), { mono: true, size: 9.5, op: 0.7 });
    }
    s += T(ox2 + side / 2, oy2 + side + 30, "row t: how much of byte s survives in the state at t", { size: 10.5, op: 0.6 });
    svg.innerHTML = s;
  }
  const ssd = { Q: 4, space: 2.2 };
  watch($("ssdDiagram"), drawSSD);
  const qBtns = [...document.querySelectorAll("#ssdQ button")];
  qBtns.forEach((bt) => bt.addEventListener("click", () => {
    ssd.Q = +bt.dataset.q;
    qBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === bt)));
    drawSSD();
  }));
  if ($("ssdDt")) {
    const upd = () => { ssd.space = +$("ssdDt").value; $("ssdDtOut").textContent = ssd.space.toFixed(1); drawSSD(); };
    $("ssdDt").addEventListener("input", upd);
    upd();
  }
}
