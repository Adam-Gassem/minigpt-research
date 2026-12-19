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

  return { $, esc, show, LN2, resolved, rgb, onTheme, hidpi, loadFailed };
})();
