// Landing page behaviour: GSAP for the entrance and scroll-linked motion, Three.js for the two
// scenes (hero dress form, compatibility map), live data from the stylist's own API.
// Server text always goes in through textContent / setAttribute (never innerHTML).

const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const finePointer = matchMedia("(pointer: fine)").matches;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const gsap = window.gsap, ScrollTrigger = window.ScrollTrigger;
if (gsap && ScrollTrigger) gsap.registerPlugin(ScrollTrigger);
const motion = !!gsap && !reduceMotion;

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k === "style") for (const [p, val] of Object.entries(v)) e.style.setProperty(p, val);
    else e.setAttribute(k, String(v));
  }
  for (const c of kids.flat()) if (c != null) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
const sameOrigin = (u) => { try { const x = new URL(u, location.href); return x.origin === location.origin ? x.pathname : ""; } catch { return ""; } };
async function getJSON(url, opts = {}) {
  const r = await fetch(url, { credentials: "same-origin", ...opts, headers: { Accept: "application/json", ...(opts.headers || {}) } });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
const postJSON = (url, body) => getJSON(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ------------------------------------------------------------------ entrance
const root = document.documentElement;
function entrance() {
  if (motion) {
    // explicit start AND end states, set before the CSS fallback lets go, so nothing reads a mid-way value
    gsap.set(".hero-title .line > span", { y: 0, yPercent: 108 });   // y: 0 drops the CSS fallback offset GSAP would otherwise inherit
    gsap.set("[data-anim='fade']", { opacity: 0, y: 20 });
    gsap.set(".float-card", { opacity: 0 });          // opacity only: their transform belongs to the parallax
    root.classList.add("is-ready");
    gsap.timeline({ defaults: { ease: "expo.out" } })
      .to(".hero-title .line > span", { y: 0, yPercent: 0, duration: 1.4, stagger: 0.12 }, 0.1)
      .to("[data-anim='fade']", { opacity: 1, y: 0, duration: 1.1, stagger: 0.08 }, 0.5)
      .to(".float-card", { opacity: 1, duration: 1.4, stagger: 0.16 }, 0.8)
      .fromTo(".nav > *", { opacity: 0, y: -10 }, { opacity: 1, y: 0, duration: 0.9, stagger: 0.06 }, 0.2);
  } else root.classList.add("is-ready");
}
(document.fonts?.ready ?? Promise.resolve()).then(() => requestAnimationFrame(entrance));
setTimeout(() => root.classList.add("is-ready"), 1500);

// ------------------------------------------------------------------ nav
const nav = $("#nav");
const onScroll = () => nav.classList.toggle("is-scrolled", scrollY > 24);
addEventListener("scroll", onScroll, { passive: true }); onScroll();
const links = $$(".nav-links a"), indicator = $(".nav-indicator");
function moveIndicator(a) {
  if (!a) { indicator.style.opacity = "0"; return; }
  indicator.style.opacity = "1"; indicator.style.width = a.offsetWidth + "px"; indicator.style.transform = `translateX(${a.offsetLeft}px)`;
}
function setActive(a) {
  links.forEach((l) => { l.classList.toggle("is-active", l === a); l.toggleAttribute("aria-current", l === a); });
  moveIndicator(a);
}
const navObserver = new IntersectionObserver((entries) => {
  for (const e of entries) if (e.isIntersecting) setActive(links.find((l) => l.getAttribute("href") === "#" + e.target.id) || null);
}, { rootMargin: "-45% 0px -50% 0px" });
[...links.map((a) => $(a.getAttribute("href"))), $("#top")].filter(Boolean).forEach((s) => navObserver.observe(s));

const menuBtn = $(".menu-btn"), menu = $("#mobile-menu");
function setMenu(open) {
  menuBtn.setAttribute("aria-expanded", String(open)); menuBtn.setAttribute("aria-label", open ? "Close menu" : "Open menu");
  menu.hidden = !open; document.body.style.overflow = open ? "hidden" : "";
}
menuBtn.addEventListener("click", () => setMenu(menu.hidden));
menu.addEventListener("click", (e) => { if (e.target.closest("a")) setMenu(false); });
addEventListener("keydown", (e) => { if (e.key === "Escape" && !menu.hidden) { setMenu(false); menuBtn.focus(); } });

// ------------------------------------------------------------------ pointer: magnetic buttons, floating cards
if (finePointer && !reduceMotion) {
  for (const b of $$(".magnetic")) {
    b.addEventListener("pointermove", (e) => {
      const r = b.getBoundingClientRect();
      b.style.setProperty("--bx", ((e.clientX - r.left - r.width / 2) * 0.22).toFixed(1) + "px");
      b.style.setProperty("--by", ((e.clientY - r.top - r.height / 2) * 0.3).toFixed(1) + "px");
    });
    b.addEventListener("pointerleave", () => { b.style.setProperty("--bx", "0px"); b.style.setProperty("--by", "0px"); });
  }
  const cards = $$(".float-card");
  addEventListener("pointermove", (e) => {
    const x = e.clientX / innerWidth - 0.5, y = e.clientY / innerHeight - 0.5;
    for (const c of cards) {
      const d = +c.dataset.depth || 1;
      c.style.setProperty("--px", (-x * 26 * d).toFixed(1) + "px"); c.style.setProperty("--py", (-y * 20 * d).toFixed(1) + "px");
    }
  }, { passive: true });
}

// ------------------------------------------------------------------ scroll-linked motion
if (motion) {
  gsap.utils.toArray(".story-text > *, .ai-head > *, .results-head > *, .map-panel > *, .final > *").forEach((n) => {
    gsap.from(n, { opacity: 0, y: 34, duration: 1.1, ease: "expo.out", scrollTrigger: { trigger: n, start: "top 88%" } });
  });
  gsap.from(".ai-steps li", { opacity: 0, x: -24, duration: 1, ease: "expo.out", stagger: 0.12,
    scrollTrigger: { trigger: ".ai-steps", start: "top 80%" } });
  gsap.from(".metric", { opacity: 0, y: 30, duration: 1, ease: "expo.out", stagger: 0.1, scrollTrigger: { trigger: ".metrics", start: "top 85%" } });
  gsap.fromTo(".final h2", { scale: 0.92, opacity: 0.4 }, { scale: 1, opacity: 1, ease: "none",
    scrollTrigger: { trigger: ".final", start: "top 85%", end: "center center", scrub: true } });
}

// ------------------------------------------------------------------ story gallery (the user's real pieces)
async function loadGallery() {
  const box = $("#story-gallery");
  try {
    const items = await getJSON("/items");
    if (!items.length) throw Object.assign(new Error("empty"), { empty: true });
    const byCat = new Map();
    for (const it of items) if (!byCat.has(it.category)) byCat.set(it.category, it);
    const pick = [...byCat.values(), ...items.filter((i) => ![...byCat.values()].includes(i))].slice(0, 4);
    box.replaceChildren(...pick.map((it) => el("figure", { class: "g-card" },
      el("img", { src: sameOrigin(it.image), alt: `${it.color} ${it.type}`, loading: "lazy" }),
      el("figcaption", { text: `${it.color} ${it.type}` }))));
    if (motion) {
      $$(".g-card", box).forEach((c, i) => gsap.fromTo(c, { yPercent: 14 + i * 9 }, { yPercent: -10 - i * 7, ease: "none",
        scrollTrigger: { trigger: box, start: "top bottom", end: "bottom top", scrub: 0.6 } }));
      gsap.from($$(".g-card", box), { opacity: 0, scale: 0.92, duration: 1.2, ease: "expo.out", stagger: 0.1, scrollTrigger: { trigger: box, start: "top 80%" } });
    }
  } catch (err) {
    box.replaceChildren(el("div", { class: "gallery-empty" }, el("div", {},
      el("p", { text: err.empty ? "Your pieces will hang here once you add them." : "Your wardrobe couldn't be loaded right now." }),
      el("a", { class: "btn btn-primary", href: "/app#add", text: "Add clothes" }))));
  }
}

// ------------------------------------------------------------------ inside the AI: real pair scores for your best outfit
async function loadAI() {
  const box = $("#ai-live");
  try {
    const [opts, rec] = await Promise.all([getJSON("/options"), postJSON("/recommend", { occasion: "any", weather: "any", n: 1 })]);
    const outfit = rec.outfits[0];
    if (!outfit) throw Object.assign(new Error("empty"), { empty: true });
    const ids = outfit.item_ids.slice(0, 4);
    const res = await postJSON("/pairs", { item_ids: ids });
    const items = res.items, score = new Map(res.pairs.map((p) => [`${p.a}-${p.b}`, p.score]));
    const get = (a, b) => score.get(`${a}-${b}`) ?? score.get(`${b}-${a}`);
    const k = items.length;
    const grid = el("div", { class: "matrix", role: "table", "aria-label": "Compatibility of every pair in this outfit",
      style: { "grid-template-columns": `repeat(${k + 1}, minmax(52px, 1fr))` } });
    const thumb = (it) => el("div", { class: "thumb", role: "rowheader" }, el("img", { src: sameOrigin(it.image), alt: `${it.color} ${it.type}` }));
    grid.append(el("div", { class: "corner", "aria-hidden": "true" }), ...items.map((it) => el("div", { class: "thumb", role: "columnheader" },
      el("img", { src: sameOrigin(it.image), alt: `${it.color} ${it.type}` }))));
    for (const a of items) {
      grid.append(thumb(a));
      for (const b of items) {
        if (a.id === b.id) { grid.append(el("div", { class: "cell diag", role: "cell", text: "–", "aria-label": "same piece" })); continue; }
        const s = get(a.id, b.id);
        grid.append(el("div", { class: "cell" + (s < 0.45 ? " low" : ""), role: "cell", style: { "--s": s.toFixed(3) },
          "aria-label": `${a.color} ${a.type} with ${b.color} ${b.type}: ${Math.round(s * 100)}%`, text: Math.round(s * 100) + "%" }));
      }
    }
    const colors = opts.color_values || {};
    box.replaceChildren(
      el("div", { class: "live-top" },
        el("span", { class: "mono", text: `Your best outfit right now · model ${rec.model || "fallback"}` }),
        el("div", { class: "live-score" }, Math.round(res.outfit_score * 100) + "%", el("small", { text: "compatibility estimate" }))),
      grid,
      el("div", { class: "swatches", "aria-label": "Main colour of each piece" },
        items.map((it) => el("span", { class: "swatch" }, el("i", { style: { "--sw": colors[it.color] || "var(--muted)" } }), `${it.color} ${it.type}`))),
      el("p", { class: "live-why", text: outfit.explanation }));
    if (motion) gsap.from($$(".cell, .thumb", box), { opacity: 0, scale: 0.8, duration: 0.8, ease: "expo.out", stagger: 0.03,
      scrollTrigger: { trigger: box, start: "top 80%" } });
  } catch (err) {
    box.replaceChildren(el("div", { class: "live-empty" },
      el("p", { text: err.empty ? "Add a top and a bottom (or a dress) and this panel shows how the model weighs every pair in your best outfit."
        : "The stylist couldn't be reached right now." }),
      el("a", { class: "btn btn-primary", href: "/app#add", text: "Add clothes" })));
  }
}

// ------------------------------------------------------------------ results: counters and bars
function countUp(node) {
  const target = parseFloat(node.dataset.count), dec = +node.dataset.decimals || 0, suf = node.dataset.suffix || "";
  const fmt = (v) => (dec === 0 ? Math.round(v).toLocaleString("en-US") : v.toFixed(dec)) + suf;
  if (reduceMotion) { node.textContent = fmt(target); return; }
  const t0 = performance.now(), dur = 1600;
  const tick = (t) => { const p = Math.min(1, (t - t0) / dur); node.textContent = fmt(target * (1 - Math.pow(1 - p, 4))); if (p < 1) requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}
const resultObserver = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    e.target.classList.contains("compare") ? e.target.classList.add("in") : countUp(e.target);
    resultObserver.unobserve(e.target);
  }
}, { rootMargin: "0px 0px -15% 0px" });
$$("[data-count]").forEach((n) => resultObserver.observe(n));
resultObserver.observe($(".compare"));

// ------------------------------------------------------------------ 3D scenes (after first paint)
function noWebGL(e) { console.warn("3D unavailable:", e?.message || e); root.classList.add("no-webgl"); }
const later = (fn) => ("requestIdleCallback" in window ? requestIdleCallback(fn, { timeout: 700 }) : setTimeout(fn, 200));
later(() => import("/static/atelier3d.js").then((m) => m.start($("#atelier"), { reduceMotion })).catch(noWebGL));
const mapSection = $("#map");
new IntersectionObserver(([e], obs) => {                // the map loads its 80 KB of data when it's near
  if (!e.isIntersecting) return;
  obs.disconnect();
  import("/static/space.js").then((m) => m.start($("#space"), {
    filters: $("#map-filters"), info: $("#map-info"), zoomIn: $("#map-zoom-in"), zoomOut: $("#map-zoom-out"),
    reset: $("#map-reset"), next: $("#map-next"), reduceMotion,
  })).then((map) => {
    if (map.shown.items < map.total.items) {
      $("#map-lede").append(` Showing ${map.shown.items.toLocaleString("en-US")} of them on this screen size.`);
    }
  }).catch(noWebGL);
}, { rootMargin: "400px 0px" }).observe(mapSection);

loadGallery();
loadAI();
