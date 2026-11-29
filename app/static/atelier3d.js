// Hero centerpiece: a tailor's dress form in a softly lit studio.
// Everything is procedural (no downloaded models): a lathe-turned torso covered in linen, a brass
// tripod stand, a satin drape whose folds move gently, and a few floating fabric swatches.
// Purely visual: it does not represent try-on, fitting or cloth simulation.
import * as THREE from "/static/vendor/three.module.min.js";
import { RoomEnvironment } from "/static/vendor/RoomEnvironment.js";

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

function torsoGeometry(segments) {
  // radius (m) by height (m): hip line, waist, bust, shoulders, neck, neck cap
  const profile = [
    [0.0, 0.00], [0.29, 0.00], [0.335, 0.10], [0.33, 0.22], [0.285, 0.38], [0.255, 0.50],
    [0.27, 0.62], [0.32, 0.76], [0.33, 0.86], [0.30, 0.97], [0.235, 1.05], [0.12, 1.10],
    [0.085, 1.14], [0.08, 1.22], [0.05, 1.245], [0.0, 1.25],
  ];
  const curve = new THREE.SplineCurve(profile.map(([r, y]) => new THREE.Vector2(r, y)));
  const pts = curve.getPoints(120);
  const g = new THREE.LatheGeometry(pts, segments);
  g.scale(1, 1, 0.74);                     // a dress form is deeper side-to-side than front-to-back
  g.computeVertexNormals();
  return g;
}

function drapeGeometry(radial, rows) {
  // an open cone from the waist down past the hip, later rippled into folds
  const g = new THREE.CylinderGeometry(0.29, 0.6, 1.0, radial, rows, true);
  g.translate(0, -0.06, 0);                // spans y in [-0.56, 0.44]
  g.userData.base = g.attributes.position.array.slice();
  return g;
}

export async function start(canvas, { reduceMotion = false } = {}) {
  const probe = document.createElement("canvas");
  if (!(probe.getContext("webgl2") || probe.getContext("webgl"))) throw new Error("WebGL not available");
  const small = matchMedia("(max-width: 860px)").matches;

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(devicePixelRatio, small ? 1.5 : 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = !small;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.55;

  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 50);
  const rig = new THREE.Group();                         // rotates the whole form
  scene.add(rig);

  // ---------------------------------------------------------------- materials (tinted from the palette)
  const formMat = new THREE.MeshPhysicalMaterial({ roughness: 0.82, sheen: 1, sheenRoughness: 0.55 });
  const metalMat = new THREE.MeshStandardMaterial({ metalness: 1, roughness: 0.28 });
  const satinMat = new THREE.MeshPhysicalMaterial({ roughness: 0.38, sheen: 1, sheenRoughness: 0.3, clearcoat: 0.25,
    clearcoatRoughness: 0.5, side: THREE.DoubleSide });
  const beltMat = new THREE.MeshPhysicalMaterial({ roughness: 0.55, clearcoat: 0.4, clearcoatRoughness: 0.35 });
  const swatchMats = [0, 1, 2].map(() => new THREE.MeshPhysicalMaterial({ roughness: 0.6, sheen: 1, sheenRoughness: 0.4, side: THREE.DoubleSide }));

  // ---------------------------------------------------------------- dress form
  const torso = new THREE.Mesh(torsoGeometry(small ? 64 : 112), formMat);
  torso.castShadow = torso.receiveShadow = true;
  rig.add(torso);
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.06, 0.04, 40), metalMat);
  cap.position.y = 1.255; rig.add(cap);
  const finial = new THREE.Mesh(new THREE.SphereGeometry(0.03, 24, 16), metalMat);
  finial.position.y = 1.3; rig.add(finial);

  // stand: pole, collar, tripod legs with feet
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 1.25, 20), metalMat);
  pole.position.y = -0.6; pole.castShadow = true; rig.add(pole);
  const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.08, 24), metalMat);
  collar.position.y = -0.95; rig.add(collar);
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2 + Math.PI / 6;
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.014, 0.5, 14), metalMat);
    leg.position.set(Math.cos(a) * 0.2, -1.12, Math.sin(a) * 0.2);
    leg.lookAt(Math.cos(a) * 0.42, -1.25, Math.sin(a) * 0.42);
    leg.rotateX(Math.PI / 2);
    leg.castShadow = true; rig.add(leg);
    const foot = new THREE.Mesh(new THREE.SphereGeometry(0.022, 16, 12), metalMat);
    foot.position.set(Math.cos(a) * 0.4, -1.32, Math.sin(a) * 0.4); rig.add(foot);
  }

  // satin drape (folds animated on the CPU: ~5k vertices) and a leather belt at the waist
  const drapeGeo = drapeGeometry(small ? 96 : 160, small ? 24 : 40);
  const drape = new THREE.Mesh(drapeGeo, satinMat);
  drape.castShadow = true; drape.receiveShadow = true;
  rig.add(drape);
  const belt = new THREE.Mesh(new THREE.TorusGeometry(0.262, 0.016, 16, 120), beltMat);
  belt.rotation.x = Math.PI / 2; belt.scale.set(1, 0.74, 1); belt.position.y = 0.47;
  rig.add(belt);

  function folds(t) {
    const pos = drapeGeo.attributes.position, base = drapeGeo.userData.base;
    for (let i = 0; i < pos.count; i++) {
      const x = base[i * 3], y = base[i * 3 + 1], z = base[i * 3 + 2];
      const theta = Math.atan2(z, x);
      const depth = (0.44 - y) / 1.0;                      // 0 at the waist, 1 at the hem
      const amp = 0.012 + 0.055 * depth * depth;
      const wave = Math.sin(theta * 11 + t * 0.9 + depth * 2.2) * amp + Math.sin(theta * 5 - t * 0.6) * amp * 0.5;
      const r = Math.hypot(x, z) + wave;
      const hemLift = Math.sin(theta * 3 + t * 0.7) * 0.03 * depth * depth;
      pos.setXYZ(i, Math.cos(theta) * r, y + hemLift, Math.sin(theta) * r * 0.78);
    }
    pos.needsUpdate = true;
    drapeGeo.computeVertexNormals();
  }
  folds(0);

  // floating fabric swatches (tailor's sample cards)
  const swatches = [];
  const swatchGeo = new THREE.PlaneGeometry(0.26, 0.34, 16, 16);
  { const p = swatchGeo.attributes.position;               // a gentle curl, like cloth on a card
    for (let i = 0; i < p.count; i++) p.setZ(i, Math.sin((p.getX(i) + 0.13) * 6) * 0.018);
    swatchGeo.computeVertexNormals(); }
  const swatchSpots = [[-0.95, 0.95, 0.15, 0.4], [0.92, 0.3, -0.2, -0.5], [-0.78, -0.35, 0.35, 0.25]];
  if (!small) swatchSpots.forEach(([x, y, z, r], i) => {
    const m = new THREE.Mesh(swatchGeo, swatchMats[i]);
    m.position.set(x, y, z); m.rotation.set(0.15, r, 0.08 * (i - 1));
    m.userData = { y, phase: i * 2.1 };                     // no shadow: a floating card would print a hard rectangle on the floor
    scene.add(m); swatches.push(m);
  });

  // ---------------------------------------------------------------- studio floor, lights, dust
  const floor = new THREE.Mesh(new THREE.CircleGeometry(2.4, 64), new THREE.ShadowMaterial({ opacity: 0.35 }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -1.345; floor.receiveShadow = true;
  scene.add(floor);
  const hemi = new THREE.HemisphereLight(0xffffff, 0x222222, 0.35);
  scene.add(hemi);
  const key = new THREE.SpotLight(0xfff1e0, 42, 12, 0.55, 0.6, 1.6);
  key.position.set(-2.2, 3.2, 2.6); key.target.position.set(0, 0.2, 0);
  key.castShadow = true; key.shadow.mapSize.set(1024, 1024); key.shadow.bias = -0.0004; key.shadow.radius = 6;
  scene.add(key, key.target);
  const rim = new THREE.DirectionalLight(0xffffff, 2.2);
  rim.position.set(2.5, 2.2, -2.8); scene.add(rim);
  const fill = new THREE.DirectionalLight(0xffffff, 0.45);
  fill.position.set(2.8, 0.6, 2.4); scene.add(fill);

  const dustN = small ? 120 : 340;
  const dustPos = new Float32Array(dustN * 3);
  for (let i = 0; i < dustN; i++) dustPos.set([(Math.random() - 0.5) * 5, Math.random() * 3.6 - 1.4, (Math.random() - 0.5) * 3 - 0.5], i * 3);
  const dustGeo = new THREE.BufferGeometry(); dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
  const dustMat = new THREE.PointsMaterial({ size: 0.012, transparent: true, opacity: 0.5, depthWrite: false });
  const dust = new THREE.Points(dustGeo, dustMat); scene.add(dust);

  // ---------------------------------------------------------------- palette
  function applyPalette() {
    const dark = css("--points-blend") === "additive";
    formMat.color.set(css("--form")); formMat.sheenColor.set(css("--form"));
    metalMat.color.set(css("--metal"));
    satinMat.color.set(css("--fabric")); satinMat.sheenColor.set(css("--fabric-sheen"));
    beltMat.color.set(css("--line-strong"));
    [css("--c1"), css("--c2"), css("--c3")].forEach((c, i) => { swatchMats[i].color.set(c); swatchMats[i].sheenColor.set(c); });
    rim.color.set(css("--accent")); rim.intensity = dark ? 2.6 : 1.4;
    hemi.intensity = dark ? 0.3 : 0.8;
    floor.material.opacity = dark ? 0.5 : 0.18;
    dustMat.color.set(css("--accent-2")); dustMat.opacity = dark ? 0.55 : 0.35;
    dustMat.blending = dark ? THREE.AdditiveBlending : THREE.NormalBlending; dustMat.needsUpdate = true;
  }
  applyPalette();
  addEventListener("palettechange", () => requestAnimationFrame(applyPalette));

  // ---------------------------------------------------------------- framing, pointer, loop
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas); resize();

  const target = { x: 0, y: 0 }, cur = { x: 0, y: 0 };
  addEventListener("pointermove", (e) => { target.x = e.clientX / innerWidth - 0.5; target.y = e.clientY / innerHeight - 0.5; }, { passive: true });
  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);

  const clock = new THREE.Clock();
  let spin = -0.5;
  function frame() {
    requestAnimationFrame(frame);
    if (!visible || document.hidden) return;
    const dt = Math.min(clock.getDelta(), 0.05), t = clock.elapsedTime;
    if (!reduceMotion) { spin += dt * 0.16; folds(t); }
    cur.x += (target.x - cur.x) * 0.04; cur.y += (target.y - cur.y) * 0.04;
    const scroll = Math.min(1, scrollY / innerHeight);
    rig.rotation.y = spin + cur.x * 0.5 + scroll * 0.9;
    const dist = small ? 5.6 : 4.6;
    camera.position.set(Math.sin(cur.x * 0.35) * dist * 0.25, 0.25 - cur.y * 0.35 + scroll * 0.3, dist + scroll * 0.8);
    camera.lookAt(0, -0.05 + scroll * 0.2, 0);
    for (const s of swatches) {
      s.position.y = s.userData.y + Math.sin(t * 0.8 + s.userData.phase) * 0.05;
      s.rotation.y += reduceMotion ? 0 : dt * 0.15;
    }
    if (!reduceMotion) dust.rotation.y += dt * 0.02;
    renderer.render(scene, camera);
  }
  frame();
}
