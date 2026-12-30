// Part 5: what the router learned. Reads the "routing" export of the MoE run in
// docs/data/techniques.json (64 validation windows, first-choice expert per token and layer).
{
  const { $, esc, loadFailed } = MG;
  const ACC = "var(--accent)", NEG = "var(--neg)";
  const EXPERT_COLOURS = ["#3b6fd8", "#e07b1f", "#2e9a4b", "#c2378f", "#a89200", "#8c5a2b", "#1aa3b8", "#d23c3c"];
  const T = (x, y, t, o = {}) =>
    `<text x="${x}" y="${y}" font-size="${o.size ?? 11}" text-anchor="${o.anchor ?? "middle"}" fill="${o.fill ?? "currentColor"}" fill-opacity="${o.op ?? 0.7}"${o.mono ? ' font-family="var(--mono)"' : ""}${o.weight ? ` font-weight="${o.weight}"` : ""}>${esc(t)}</text>`;
  const show = (t) => (t === "<|endoftext|>" ? "⟨end⟩" : t.replace(/\n/g, "↵").replace(/^ /, "␣"));
  const pct = (v) => `${Math.round(v * 100)}%`;

  // A wide SVG keeps a readable size on phones and scrolls inside its panel.
  function fitWide(svg, W, H, minW = 680) {
    svg.style.minWidth = svg.parentElement.clientWidth < 640 ? `${minW}px` : "";
    const w = svg.clientWidth;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.style.height = `${Math.round((H * w) / W)}px`;
  }

  function layerButtons(el, n, initial, onPick) {
    el.innerHTML = `<span class="lbl">layer</span>`;
    const buttons = [];
    for (let i = 0; i < n; i++) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = i + 1;
      b.addEventListener("click", () => pick(i));
      el.appendChild(b);
      buttons.push(b);
    }
    function pick(i) {
      buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
      onPick(i);
    }
    pick(initial);
  }

  // ---------- figure 5: how much the token decides ----------
  function drawPurity(R) {
    const svg = $("purityChart"), w = svg.clientWidth;
    if (!w) return;
    const L = R.layers, W = Math.max(w, 420), H = 250;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.style.height = `${Math.round((H * w) / W)}px`;
    const m = { l: 44, r: 12, t: 30, b: 34 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    const Y = (v) => m.t + ph * (1 - v), slot = pw / L.length, bw = Math.min(26, slot / 3);
    let s = "";
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" stroke-opacity="${v ? 0.08 : 0.3}"/>`;
      s += T(m.l - 6, Y(v) + 4, pct(v), { anchor: "end", size: 10.5, op: 0.55 });
    });
    L.forEach((l, i) => {
      const cx = m.l + slot * (i + 0.5);
      s += `<rect x="${cx - bw - 1}" y="${Y(l.purity)}" width="${bw}" height="${Y(0) - Y(l.purity)}" fill="${ACC}" fill-opacity="0.8" rx="2"/>`;
      s += `<rect x="${cx + 1}" y="${Y(l.purity_shuffled)}" width="${bw}" height="${Y(0) - Y(l.purity_shuffled)}" fill="currentColor" fill-opacity="0.22" rx="2"/>`;
      s += T(cx - bw / 2 - 1, Y(l.purity) - 5, pct(l.purity), { size: 10, op: 0.8 });
      s += T(cx, H - m.b + 16, String(i + 1), { size: 11 });
    });
    s += T(m.l + pw / 2, H - 4, "layer", { size: 11, op: 0.6 });
    s += `<rect x="${m.l + 4}" y="8" width="10" height="10" fill="${ACC}" fill-opacity="0.8" rx="2"/>` + T(m.l + 19, 17, "trained router", { anchor: "start", size: 11 });
    s += `<rect x="${m.l + 120}" y="8" width="10" height="10" fill="currentColor" fill-opacity="0.22" rx="2"/>` + T(m.l + 135, 17, "same choices, shuffled across tokens", { anchor: "start", size: 11 });
    svg.innerHTML = s;
  }

  // ---------- figure 6: token kinds x experts ----------
  function drawLift(R, layer) {
    const svg = $("liftChart");
    if (!svg.parentElement.clientWidth) return;
    const l = R.layers[layer], E = l.load.length, K = R.kinds.length, nTok = 6;
    const W = 760, lab = 150, cw = (W - lab - 8) / E, rh = 27, top = 46, listTop = top + K * rh + 22;
    const H = listTop + nTok * 16 + 10;
    fitWide(svg, W, H);
    let s = "";
    for (let e = 0; e < E; e++) {
      const x = lab + e * cw + cw / 2;
      s += T(x, 16, `E${e + 1}`, { size: 12, weight: 600, op: 0.85, fill: EXPERT_COLOURS[e] });
      s += T(x, 32, `${(l.load[e] * 100).toFixed(1)}% load`, { size: 9.5, op: 0.5 });
    }
    R.kinds.forEach((k, r) => {
      const y = top + r * rh;
      s += T(lab - 10, y + rh / 2 + 4, k, { anchor: "end", size: 11, op: 0.8 });
      s += T(lab - 10, y + rh / 2 + 15, `${(R.kind_share[r] * 100).toFixed(1)}% of tokens`, { anchor: "end", size: 8.5, op: 0.45 });
      for (let e = 0; e < E; e++) {
        const v = l.lift[r][e], x = lab + e * cw;
        const strength = Math.min(Math.abs(Math.log2(Math.max(v, 1 / 16))) / 3, 1);
        const col = v >= 1 ? NEG : ACC;
        s += `<rect x="${x + 1.5}" y="${y + 1.5}" width="${cw - 3}" height="${rh - 3}" rx="3" fill="${col}" fill-opacity="${(0.06 + 0.6 * strength).toFixed(2)}"/>`;
        s += T(x + cw / 2, y + rh / 2 + 4, v < 0.05 ? "0" : `${v.toFixed(v >= 10 ? 0 : 1)}×`, { size: 10.5, op: strength > 0.6 ? 0.95 : 0.65 });
      }
    });
    s += T(lab - 10, listTop + 12, "most specific", { anchor: "end", size: 10, op: 0.55 });
    s += T(lab - 10, listTop + 25, "tokens", { anchor: "end", size: 10, op: 0.55 });
    for (let e = 0; e < E; e++) {
      l.specific[e].slice(0, nTok).forEach((t, j) => {
        s += T(lab + e * cw + cw / 2, listTop + 12 + j * 16, show(t), { size: 10.5, op: 0.8, mono: true });
      });
    }
    svg.innerHTML = s;
  }

  // ---------- figure 7: one sentence through the layers ----------
  function drawRoute(R, layer) {
    const ex = R.example, box = $("routeText");
    let h = "";
    ex.tokens.forEach((t, i) => {
      const e = ex.experts[layer][i], c = EXPERT_COLOURS[e];
      const label = t === "\n" ? "↵" : esc(t).replace(/^ /, "&nbsp;");
      h += `<span class="rt" style="background:color-mix(in srgb, ${c} 26%, transparent);border-color:color-mix(in srgb, ${c} 70%, transparent)" title="E${e + 1}">${label}<sub>${e + 1}</sub></span>`;
      if (t === "\n") h += "<br>";
    });
    box.innerHTML = h;
  }

  function legend() {
    $("routeLegend").innerHTML = EXPERT_COLOURS.map(
      (c, e) => `<span class="rt" style="background:color-mix(in srgb, ${c} 26%, transparent);border-color:color-mix(in srgb, ${c} 70%, transparent)">E${e + 1}</span>`,
    ).join(" ");
  }

  function start(D) {
    const run = D.runs.find((r) => r.name === "fineweb-moe-s0");
    const R = run && run.routing;
    if (!R) return;
    const n = R.layers.length;
    let liftLayer = 0;
    new ResizeObserver(() => drawPurity(R)).observe($("purityChart"));
    layerButtons($("liftLayers"), n, 0, (i) => { liftLayer = i; drawLift(R, i); });
    new ResizeObserver(() => drawLift(R, liftLayer)).observe($("liftChart").parentElement);
    legend();
    layerButtons($("routeLayers"), n, 0, (i) => drawRoute(R, i));
  }

  fetch("data/techniques.json").then((r) => r.json()).then(start).catch(loadFailed);
}
