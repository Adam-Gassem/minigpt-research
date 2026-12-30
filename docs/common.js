// Helpers shared by every article page.
window.MG = (() => {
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
  const rgb = (name) => resolved(name).match(/\d+(\.\d+)?/g).slice(0, 3).map(Number);

  // on narrow screens the article nav scrolls sideways: bring the current page's link into view
  const navBar = document.querySelector(".parts"), current = navBar?.querySelector("[aria-current=page]");
  if (navBar && current && navBar.scrollWidth > navBar.clientWidth)
    navBar.scrollLeft = current.offsetLeft - navBar.offsetLeft - (navBar.clientWidth - current.offsetWidth) / 2;

  // table of contents: highlight the section in view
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

  // wide figures extend under the fixed table of contents: fade it out while one overlaps it
  const toc = document.querySelector(".toc");
  const wides = [...document.querySelectorAll(".wide")];
  let tocQueued = false;
  const updateToc = () => {
    tocQueued = false;
    if (!toc || getComputedStyle(toc).display === "none") return;
    const t = toc.getBoundingClientRect();
    const hit = wides.some((f) => {
      const r = f.getBoundingClientRect();
      return r.left < t.right + 16 && r.bottom > t.top - 16 && r.top < t.bottom + 16;
    });
    toc.classList.toggle("hidden", hit);
  };
  const queueToc = () => {
    if (!tocQueued) {
      tocQueued = true;
      requestAnimationFrame(updateToc);
    }
  };
  addEventListener("scroll", queueToc, { passive: true });
  addEventListener("resize", queueToc);
  queueToc();

  // copy button for the reproduce command
  const copy = $("copy");
  if (copy)
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("cmd").textContent);
        copy.textContent = "Copied";
      } catch {
        copy.textContent = "Select to copy";
      }
      setTimeout(() => (copy.textContent = "Copy"), 1600);
    });

  // maths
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

  // redraw callbacks when the colour scheme changes
  const redraws = [];
  const onTheme = (fn) => redraws.push(fn);
  new MutationObserver(() => redraws.forEach((f) => f())).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => redraws.forEach((f) => f()));

  // a canvas sized for the screen's pixel density; returns its 2d context in CSS pixels
  const hidpi = (cv, w, h) => {
    const dpr = devicePixelRatio || 1;
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  };

  const loadFailed = (err) => {
    console.error(err);
    const p = document.createElement("p");
    p.textContent = "The figures need the data files. Serve the docs folder over HTTP: python -m http.server -d docs";
    document.querySelector(".summary").after(p);
  };

  // Hover readout for line charts. Tag each polyline with data-name, data-vals and data-heads
  // ("|"-separated, one entry per point) and call hover(svg) after every redraw.
  const hover = (svg) => {
    if (svg._hoverBound) return;
    svg._hoverBound = true;
    const clear = () => svg.querySelector("g.hov")?.remove();
    const move = (e) => {
      const lines = [...svg.querySelectorAll("polyline[data-name]")];
      if (!lines.length) return;
      const rect = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
      const k = vb && vb.width ? vb.width / rect.width : 1;
      const mx = (e.clientX - rect.left) * k;
      let best = null;
      const rows = lines.map((pl) => {
        const pts = pl.getAttribute("points").trim().split(/\s+/).map((q) => q.split(",").map(Number));
        let j = 0;
        pts.forEach((q, i) => { if (Math.abs(q[0] - mx) < Math.abs(pts[j][0] - mx)) j = i; });
        const d = Math.abs(pts[j][0] - mx);
        const row = { pl, x: pts[j][0], y: pts[j][1], j, d };
        if (!best || d < best.d) best = row;
        return row;
      });
      if (best.d > 40 * k) return clear();
      clear();
      const col = (pl) => pl.getAttribute("stroke");
      const head = (best.pl.dataset.heads || "").split("|")[best.j] || "";
      const texts = rows.filter((r) => Math.abs(r.x - best.x) < 12 * k).map((r) => [col(r.pl), `${r.pl.dataset.name}: ${(r.pl.dataset.vals || "").split("|")[r.j]}`]);
      const W = vb && vb.width ? vb.width : rect.width, top = Math.min(...rows.map((r) => r.y)) - 6;
      const bw = Math.max(head.length, ...texts.map(([, t]) => t.length)) * 6.3 + 16, bh = 16 * (texts.length + (head ? 1 : 0)) + 8;
      const bx = Math.max(4, Math.min(W - bw - 4, best.x + 12 + bw > W ? best.x - 12 - bw : best.x + 12)), by = Math.max(4, Math.min(top, (vb && vb.height ? vb.height : rect.height) - bh - 4));
      let g = `<g class="hov" pointer-events="none"><line x1="${best.x}" x2="${best.x}" y1="0" y2="${vb && vb.height ? vb.height : rect.height}" stroke="currentColor" stroke-opacity="0.25"/>`;
      rows.filter((r) => Math.abs(r.x - best.x) < 12 * k).forEach((r) => { g += `<circle cx="${r.x}" cy="${r.y}" r="4.5" fill="${col(r.pl)}" stroke="var(--panel)" stroke-width="1.5"/>`; });
      g += `<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="6" fill="var(--bg)" fill-opacity="0.94" stroke="currentColor" stroke-opacity="0.2"/>`;
      let ty = by + 17;
      if (head) { g += `<text x="${bx + 8}" y="${ty}" font-size="11" font-weight="600" fill="currentColor" fill-opacity="0.85">${esc(head)}</text>`; ty += 16; }
      texts.forEach(([c, t]) => { g += `<text x="${bx + 8}" y="${ty}" font-size="11" fill="${c}">${esc(t)}</text>`; ty += 16; });
      svg.insertAdjacentHTML("beforeend", g + "</g>");
    };
    svg.addEventListener("pointermove", move);
    svg.addEventListener("pointerdown", move);
    svg.addEventListener("pointerleave", clear);
  };

  return { $, esc, show, LN2, resolved, rgb, onTheme, hidpi, loadFailed, hover };
})();
