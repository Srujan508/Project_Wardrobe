// Runs synchronously in <head> (before first paint) so the page never flashes the wrong palette.
// Also mounts the palette switcher into any element with [data-palette-switch].
(function () {
  var KEY = "wardrobe.palette";
  var PALETTES = [
    ["atelier", "Espresso Camel (dark, warm neutrals)"],
    ["midnight", "Midnight Iris (dark)"],
    ["graphite", "Graphite Copper (dark)"],
    ["porcelain", "Porcelain Cobalt (light)"],
    ["sage", "Sage Atelier (light)"],
  ];
  var valid = PALETTES.map(function (p) { return p[0]; });
  function stored() { try { return localStorage.getItem(KEY); } catch (e) { return null; } }
  function preferred() {
    var s = stored();
    if (valid.indexOf(s) >= 0) return s;
    return "atelier";                                  // the house palette; others are one click away
  }
  var root = document.documentElement;
  root.setAttribute("data-palette", preferred());
  // "js": enables entrance animations. If the page script never runs, show everything anyway.
  root.classList.add("js");
  setTimeout(function () { root.classList.add("is-ready"); }, 2500);

  function set(name) {
    if (valid.indexOf(name) < 0) return;
    root.setAttribute("data-palette", name);
    try { localStorage.setItem(KEY, name); } catch (e) { /* private mode: still applies this visit */ }
    document.querySelectorAll("[data-palette-choice]").forEach(function (b) {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-palette-choice") === name));
    });
    window.dispatchEvent(new CustomEvent("palettechange", { detail: name }));
  }
  window.wardrobePalette = { set: set, get: function () { return root.getAttribute("data-palette"); }, list: PALETTES };

  function mount() {
    document.querySelectorAll("[data-palette-switch]").forEach(function (host) {
      if (host.childElementCount) return;
      host.classList.add("palette-switch");
      host.setAttribute("role", "group");
      host.setAttribute("aria-label", "Colour palette");
      PALETTES.forEach(function (p) {
        var b = document.createElement("button");
        b.type = "button";
        b.setAttribute("data-palette-choice", p[0]);
        b.setAttribute("aria-label", p[1]);
        b.title = p[1];
        b.setAttribute("aria-pressed", String(p[0] === root.getAttribute("data-palette")));
        b.addEventListener("click", function () { set(p[0]); });
        host.appendChild(b);
      });
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();
