// Part 6: four designs of looped transformers (schematic).
{
  const { $ } = MG;
  const ACC = "var(--accent)", NEG = "var(--neg)", C3 = "var(--c3)", C4 = "#9b6bd6";
  const T = (x, y, t, o = {}) =>
    `<text x="${x}" y="${y}" font-size="${o.size ?? 11}" text-anchor="${o.anchor ?? "middle"}" fill="${o.fill ?? "currentColor"}" fill-opacity="${o.op ?? 0.75}"${o.weight ? ` font-weight="${o.weight}"` : ""}>${t}</text>`;
  const R = (x, y, w, h, col, op = 0.2, rx = 5) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${col}" fill-opacity="${op}" stroke="${col}" stroke-opacity="0.75"/>`;
  const arrowDefs = `<defs><marker id="ah-l" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" fill-opacity="0.6"/></marker></defs>`;
  const up = (x, y1, y2) => `<line x1="${x}" x2="${x}" y1="${y1}" y2="${y2}" stroke="currentColor" stroke-opacity="0.45" marker-end="url(#ah-l)"/>`;
  const loopArrow = (x, yTop, yBot, label) =>
    `<path d="M${x},${yTop} C${x + 34},${yTop} ${x + 34},${yBot} ${x},${yBot}" fill="none" stroke="currentColor" stroke-opacity="0.55" marker-end="url(#ah-l)"/>` +
    T(x + 30, (yTop + yBot) / 2 + 4, label, { anchor: "start", size: 10.5, op: 0.7 });

  function draw() {
    const svg = $("designDiagram");
    if (svg.parentElement.clientWidth < 640) svg.style.minWidth = "700px";
    const w = svg.clientWidth;
    if (!w) return;
    const W = Math.max(w, 760), H = 330;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("preserveAspectRatio", "xMinYMin meet");
    svg.style.height = `${Math.round(H * (w / W))}px`;
    const pw = W / 4, bw = 92, bh = 24;
    let s = arrowDefs;
    const panel = (k, title, sub) => T(k * pw + pw / 2 - 12, 20, title, { size: 12, weight: 600, op: 0.9 }) + T(k * pw + pw / 2 - 12, 36, sub, { size: 10, op: 0.55 });
    const cx = (k) => k * pw + pw / 2 - 12 - bw / 2;
    // (a) plain loop
    s += panel(0, "(a) plain loop", "ours: whole stack × R");
    let x = cx(0);
    s += T(x + bw / 2, 312, "embedding", { size: 10.5 }) + up(x + bw / 2, 300, 272);
    s += R(x, 216, bw, bh, ACC) + T(x + bw / 2, 232, "block 1", { size: 10.5 });
    s += R(x, 180, bw, bh, NEG) + T(x + bw / 2, 196, "block 2", { size: 10.5 });
    s += `<rect x="${x - 6}" y="174" width="${bw + 12}" height="72" rx="8" fill="none" stroke="currentColor" stroke-opacity="0.35" stroke-dasharray="4 3"/>`;
    s += up(x + bw / 2, 270, 242) + loopArrow(x + bw + 6, 178, 242, "× R");
    s += up(x + bw / 2, 174, 120) + T(x + bw / 2, 108, "output", { size: 10.5 });
    s += T(x + bw / 2, 76, "fixed R in training", { size: 10, op: 0.55 }) + T(x + bw / 2, 90, "and evaluation", { size: 10, op: 0.55 });
    // (b) recurrent depth
    s += panel(1, "(b) recurrent depth", "prelude, looped core, coda");
    x = cx(1);
    s += T(x + bw / 2, 312, "embedding", { size: 10.5 }) + up(x + bw / 2, 300, 282);
    s += R(x, 256, bw, bh, "currentColor", 0.08) + T(x + bw / 2, 272, "prelude", { size: 10.5 });
    s += up(x + bw / 2, 255, 226);
    s += R(x, 190, bw, 34, C3, 0.22) + T(x + bw / 2, 205, "core", { size: 10.5 }) + T(x + bw / 2, 218, "state + input", { size: 9.5, op: 0.6 });
    s += loopArrow(x + bw, 194, 220, "× r");
    s += `<path d="M${x - 4},268 C${x - 30},268 ${x - 30},210 ${x - 2},210" fill="none" stroke="${C3}" stroke-opacity="0.7" stroke-dasharray="3 3" marker-end="url(#ah-l)"/>` + T(x - 30, 246, "input", { anchor: "end", size: 9.5, op: 0.6 }) + T(x - 30, 258, "re-injected", { anchor: "end", size: 9.5, op: 0.6 });
    s += up(x + bw / 2, 189, 162) + R(x, 136, bw, bh, "currentColor", 0.08) + T(x + bw / 2, 152, "coda", { size: 10.5 });
    s += up(x + bw / 2, 135, 120) + T(x + bw / 2, 108, "output", { size: 10.5 });
    s += T(x + bw / 2, 76, "r sampled in training,", { size: 10, op: 0.55 }) + T(x + bw / 2, 90, "raised at test time", { size: 10, op: 0.55 });
    // (c) adaptive per token
    s += panel(2, "(c) depth per token", "a router picks the passes");
    x = cx(2);
    const toks = ["the", "cat", "sat"], depth = [1, 3, 2];
    toks.forEach((t, i) => {
      const tx = x + 6 + i * 32;
      s += T(tx + 12, 312, t, { size: 10.5 });
      for (let d = 0; d < 3; d++) {
        const y = 270 - d * 40, on = d < depth[i];
        s += `<rect x="${tx}" y="${y}" width="24" height="24" rx="4" fill="${on ? C4 : "currentColor"}" fill-opacity="${on ? 0.4 : 0.04}" stroke="${on ? C4 : "currentColor"}" stroke-opacity="${on ? 0.8 : 0.2}" ${on ? "" : 'stroke-dasharray="2 2"'}/>`;
      }
    });
    s += T(x + bw + 18, 286, "pass 1", { anchor: "start", size: 9.5, op: 0.6 }) + T(x + bw + 18, 246, "pass 2", { anchor: "start", size: 9.5, op: 0.6 }) + T(x + bw + 18, 206, "pass 3", { anchor: "start", size: 9.5, op: 0.6 });
    s += T(x + bw / 2, 170, "same shared block,", { size: 10, op: 0.55 }) + T(x + bw / 2, 184, "1 to 3 passes per token", { size: 10, op: 0.55 });
    s += T(x + bw / 2, 76, "easy tokens exit early:", { size: 10, op: 0.55 }) + T(x + bw / 2, 90, "less compute on average", { size: 10, op: 0.55 });
    // (d) relaxed sharing
    s += panel(3, "(d) relaxed sharing", "shared block + per-pass LoRA");
    x = cx(3);
    s += T(x + bw / 2, 312, "embedding", { size: 10.5 }) + up(x + bw / 2, 300, 282);
    [0, 1, 2].forEach((d) => {
      const y = 256 - d * 46;
      s += R(x, y, bw - 26, bh, ACC) + T(x + (bw - 26) / 2, y + 16, "shared", { size: 10.5 });
      s += R(x + bw - 22, y, 22, bh, NEG, 0.35, 4) + T(x + bw - 11, y + 16, `Δ${d + 1}`, { size: 9.5 });
      if (d < 2) s += up(x + bw / 2 - 13, y - 1, y - 20);
    });
    s += up(x + bw / 2 - 13, 163, 120) + T(x + bw / 2, 108, "output", { size: 10.5 });
    s += T(x + bw / 2, 76, "low-rank Δ per pass:", { size: 10, op: 0.55 }) + T(x + bw / 2, 90, "a little storage back", { size: 10, op: 0.55 });
    svg.innerHTML = s;
  }
  new ResizeObserver(draw).observe($("designDiagram"));
}
