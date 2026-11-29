// The compatibility map: the trained model's space, in 3D.
// 3,106 real held-out Polyvore items, placed by Model A (t-SNE of its 128-number space) and
// coloured by category. Each thread joins the pieces of one real outfit. Nothing here is generated:
// points, categories and outfits all come from data/space.json (scripts/export_space.py).
import * as THREE from "/static/vendor/three.module.min.js";
import { OrbitControls } from "/static/vendor/OrbitControls.js";

export const MAIN = ["tops", "bottoms", "all-body", "shoes", "outerwear"];
export const LABEL = { "all-body": "dresses", tops: "tops", bottoms: "bottoms", shoes: "shoes", outerwear: "outerwear",
  bags: "bags", jewellery: "jewellery", accessories: "accessories", hats: "hats", scarves: "scarves", sunglasses: "sunglasses" };
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const groupOf = (cat) => (MAIN.includes(cat) ? cat : "accessories");

/**
 * start(canvas, ui) where ui = { filters, info, zoomIn, zoomOut, reset, next, reduceMotion }
 * (all optional DOM elements). Returns an object with select(outfitIndex).
 */
export async function start(canvas, ui = {}) {
  const probe = document.createElement("canvas");
  if (!(probe.getContext("webgl2") || probe.getContext("webgl"))) throw new Error("WebGL not available");
  const data = await (await fetch("/static/data/space.json")).json();
  const small = matchMedia("(max-width: 860px)").matches;
  const coarse = matchMedia("(pointer: coarse)").matches;
  const reduceMotion = !!ui.reduceMotion;

  const outfits = small ? data.outfits.slice(0, 380) : data.outfits;
  const used = [...new Set(outfits.flat())].sort((a, b) => a - b);
  const remap = new Map(used.map((old, i) => [old, i]));
  const N = used.length, SCALE = 2.3;
  const pos = new Float32Array(N * 3), catIdx = new Uint8Array(N);
  used.forEach((old, i) => {
    for (let k = 0; k < 3; k++) pos[i * 3 + k] = data.points[old * 3 + k] * SCALE;
    catIdx[i] = data.category[old];
  });
  const catName = (p) => data.categories[catIdx[p]];
  const groups = outfits.map((g) => g.map((o) => remap.get(o)));
  const outfitOf = new Map();
  groups.forEach((g, gi) => g.forEach((p) => { if (!outfitOf.has(p)) outfitOf.set(p, gi); }));

  // ---------------------------------------------------------------- scene
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: !small, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, small ? 1.5 : 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 80);
  const HOME = new THREE.Vector3(0, 0.4, small ? 9.2 : 7.4);
  camera.position.copy(HOME);
  const world = new THREE.Group(); scene.add(world);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const colors = new Float32Array(N * 3), sizes = new Float32Array(N), lit = new Float32Array(N), shown = new Float32Array(N).fill(1);
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.setAttribute("size", new THREE.BufferAttribute(sizes, 1));
  geo.setAttribute("lit", new THREE.BufferAttribute(lit, 1));
  geo.setAttribute("shown", new THREE.BufferAttribute(shown, 1));
  const pointMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: { uPixel: { value: renderer.getPixelRatio() }, uDim: { value: 0.55 } },
    vertexShader: `
      attribute vec3 color; attribute float size; attribute float lit; attribute float shown;
      uniform float uPixel; varying vec3 vColor; varying float vAlpha; varying float vLit;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        float depth = clamp((-mv.z - 3.0) / 9.0, 0.0, 1.0);
        gl_PointSize = size * uPixel * (1.0 + lit * 1.5) * (10.0 / -mv.z) * mix(0.55, 1.0, shown);
        vColor = color; vLit = lit; vAlpha = mix(1.0, 0.3, depth) * mix(0.07, 1.0, max(shown, lit));
      }`,
    fragmentShader: `
      uniform float uDim; varying vec3 vColor; varying float vAlpha; varying float vLit;
      void main() {
        float d = length(gl_PointCoord - 0.5);
        if (d > 0.5) discard;
        float a = smoothstep(0.5, 0.0, d) * vAlpha * mix(uDim, 1.0, vLit);
        gl_FragColor = vec4(vColor * (0.85 + 0.6 * vLit), a);
      }`,
  });
  const points = new THREE.Points(geo, pointMat);
  world.add(points);

  const segs = [];
  for (const g of groups) for (let i = 0; i + 1 < g.length; i++) segs.push(g[i], g[i + 1]);
  const lineGeo = new THREE.BufferGeometry();
  const lp = new Float32Array(segs.length * 3);
  segs.forEach((p, i) => lp.set(pos.subarray(p * 3, p * 3 + 3), i * 3));
  lineGeo.setAttribute("position", new THREE.BufferAttribute(lp, 3));
  const lineMat = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.06, depthWrite: false });
  world.add(new THREE.LineSegments(lineGeo, lineMat));

  const hiGeo = new THREE.BufferGeometry();
  hiGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(32 * 2 * 3), 3));
  const hiMat = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.9, depthWrite: false });
  world.add(new THREE.LineSegments(hiGeo, hiMat));

  // ---------------------------------------------------------------- palette
  function applyPalette() {
    const additive = css("--points-blend") === "additive";
    pointMat.blending = additive ? THREE.AdditiveBlending : THREE.NormalBlending;
    pointMat.uniforms.uDim.value = additive ? 0.5 : 0.75;
    pointMat.needsUpdate = true;
    const main = ["--c1", "--c2", "--c3", "--c4", "--c5"].map((v) => new THREE.Color(css(v)));
    const misc = new THREE.Color(css("--c-misc"));
    for (let i = 0; i < N; i++) {
      const m = MAIN.indexOf(catName(i));
      (m >= 0 ? main[m] : misc).toArray(colors, i * 3);
      sizes[i] = m >= 0 ? 7.5 : 4.5;
    }
    geo.attributes.color.needsUpdate = true; geo.attributes.size.needsUpdate = true;
    lineMat.color.set(css("--ink")); hiMat.color.set(css("--accent"));
    lineMat.opacity = additive ? 0.07 : 0.06;
    ui.filters?.querySelectorAll("[data-group]").forEach((b) => {
      const g = b.dataset.group, k = MAIN.indexOf(g);
      b.style.setProperty("--c", css(k >= 0 ? `--c${k + 1}` : "--c-misc"));
    });
  }

  // ---------------------------------------------------------------- category filters (real categories only)
  const counts = {};
  for (let i = 0; i < N; i++) { const g = groupOf(catName(i)); counts[g] = (counts[g] || 0) + 1; }
  const hidden = new Set();
  if (ui.filters) {
    const order = [...MAIN, "accessories"].filter((g) => counts[g]);
    ui.filters.replaceChildren(...order.map((g) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "chip"; b.dataset.group = g; b.setAttribute("aria-pressed", "true");
      const dot = document.createElement("i"); dot.setAttribute("aria-hidden", "true");
      const n = document.createElement("small"); n.textContent = counts[g].toLocaleString("en-US");
      b.append(dot, LABEL[g] || g, " ", n);
      b.addEventListener("click", () => {
        hidden.has(g) ? hidden.delete(g) : hidden.add(g);
        b.setAttribute("aria-pressed", String(!hidden.has(g)));
        for (let i = 0; i < N; i++) shown[i] = hidden.has(groupOf(catName(i))) ? 0 : 1;
        geo.attributes.shown.needsUpdate = true;
      });
      return b;
    }));
  }
  applyPalette();
  addEventListener("palettechange", () => requestAnimationFrame(applyPalette));

  // ---------------------------------------------------------------- outfit selection + info panel
  let current = -1;
  function describe(gi) {
    if (!ui.info) return;
    const g = groups[gi];
    const head = document.createElement("p"); head.className = "map-info-head";
    const b = document.createElement("b"); b.textContent = `A real outfit of ${g.length} pieces`;
    head.append(b);
    const list = document.createElement("ul"); list.className = "map-info-list";
    for (const p of g) {
      const li = document.createElement("li"), dot = document.createElement("i");
      const k = MAIN.indexOf(catName(p));
      dot.style.setProperty("--c", css(k >= 0 ? `--c${k + 1}` : "--c-misc"));
      li.append(dot, LABEL[catName(p)] || catName(p));
      list.append(li);
    }
    const note = document.createElement("p"); note.className = "map-info-note";
    note.textContent = "Put together by a Polyvore user, never seen by the model during training.";
    ui.info.replaceChildren(head, list, note);
  }
  function select(gi) {
    if (gi === current || gi < 0) return;
    current = gi;
    lit.fill(0);
    const arr = hiGeo.attributes.position.array; let n = 0;
    const g = groups[gi];
    g.forEach((p) => { lit[p] = 1; });
    for (let i = 0; i < g.length; i++) for (let j = i + 1; j < g.length && n + 6 <= arr.length; j++) {
      arr.set(pos.subarray(g[i] * 3, g[i] * 3 + 3), n); n += 3;
      arr.set(pos.subarray(g[j] * 3, g[j] * 3 + 3), n); n += 3;
    }
    hiGeo.setDrawRange(0, n / 3); hiGeo.attributes.position.needsUpdate = true;
    geo.attributes.lit.needsUpdate = true;
    describe(gi);
  }
  const tour = groups.map((g, i) => [g.length, i]).filter(([n]) => n >= 4).map(([, i]) => i);
  let tourIdx = 0, lastTouch = 0;
  select(tour[0] ?? 0);
  const nextOutfit = () => { tourIdx = (tourIdx + 1) % tour.length; select(tour[tourIdx]); };
  setInterval(() => { if (!document.hidden && visible && performance.now() - lastTouch > 6000) nextOutfit(); }, 3400);

  // ---------------------------------------------------------------- controls
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.dampingFactor = 0.07;
  controls.enablePan = false; controls.minDistance = 3.2; controls.maxDistance = 13;
  controls.rotateSpeed = 0.6; controls.zoomSpeed = 0.7;
  controls.autoRotate = !reduceMotion; controls.autoRotateSpeed = 0.45;
  controls.enableZoom = coarse;                    // pinch zoom on touch; wheel only after a click (see below)
  controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_ROTATE };
  const engage = () => { lastTouch = performance.now(); controls.autoRotate = false; };
  controls.addEventListener("start", engage);
  canvas.addEventListener("pointerdown", () => { controls.enableZoom = true; });
  canvas.addEventListener("pointerleave", () => { if (!coarse) controls.enableZoom = false; });
  const dolly = (f) => {
    engage();
    const d = camera.position.length() * f;
    if (d >= controls.minDistance && d <= controls.maxDistance) camera.position.multiplyScalar(f);
  };
  ui.zoomIn?.addEventListener("click", () => dolly(0.82));
  ui.zoomOut?.addEventListener("click", () => dolly(1.22));
  ui.reset?.addEventListener("click", () => { camera.position.copy(HOME); controls.target.set(0, 0, 0); controls.autoRotate = !reduceMotion; lastTouch = 0; });
  ui.next?.addEventListener("click", () => { engage(); nextOutfit(); });

  // hover (mouse) or tap (touch) a point to trace its outfit
  const ray = new THREE.Raycaster(); ray.params.Points.threshold = 0.07;
  const ndc = new THREE.Vector2();
  function pick(e) {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObject(points).find((h) => shown[h.index] || lit[h.index]);
    return hit && outfitOf.has(hit.index) ? outfitOf.get(hit.index) : -1;
  }
  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse" || e.buttons) return;
    const gi = pick(e);
    canvas.style.cursor = gi >= 0 ? "pointer" : "grab";
    if (gi >= 0) { lastTouch = performance.now(); select(gi); }
  });
  canvas.addEventListener("click", (e) => { const gi = pick(e); if (gi >= 0) { engage(); select(gi); } });

  // ---------------------------------------------------------------- size, visibility, loop
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas); resize();
  let visible = false;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);
  const clock = new THREE.Clock();
  function frame() {
    requestAnimationFrame(frame);
    if (!visible || document.hidden) return;
    controls.update(clock.getDelta());
    hiMat.opacity = 0.65 + 0.3 * Math.sin(clock.elapsedTime * 2.2);
    renderer.render(scene, camera);
  }
  frame();
  return { select, next: nextOutfit, total: { items: data.meta.items, outfits: data.meta.outfits },
           shown: { items: N, outfits: groups.length } };
}
