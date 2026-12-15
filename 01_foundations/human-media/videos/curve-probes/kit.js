/* Drawing kit: one frame is one SVG string on a 1280 by 720 canvas.
   Thin line art on a near-black ground, serif italics for names, sans for numbers. */
"use strict";

const C = {
  bg: "#080C14", ink: "#F1F4F8", slate: "#8796AC", faint: "#3B475A",
  blue: "#62C9F4", gold: "#FFD166", green: "#69DEAB", violet: "#B6A0FA",
  coral: "#FF867C", rose: "#DE8CF4", pale: "#C5D0E0",
};
const { PI, sin, cos, abs, min, max, hypot, sqrt, atan2 } = Math;
const clamp = (t) => max(0, min(1, t));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = (t) => ((t = clamp(t)), t * t * (3 - 2 * t));
const ramp = (t, a, b) => ease((t - a) / (b - a));
const fmt = (n) => Math.round(n * 100) / 100;
const num = (n, places = 2) => String(Number(n.toFixed(places))).replace("-", "−");
const polar = (x, y, r, a) => [x + r * cos(a), y - r * sin(a)];
const mix = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];
const locus = (f, n = 80) => Array.from({ length: n + 1 }, (_, i) => f(i / n));
const join = (pts) => "M" + pts.map(([x, y]) => fmt(x) + " " + fmt(y)).join(" L");
const stroke = (c, w, dash) =>
  ' stroke="' + c + '" stroke-width="' + fmt(w) + '"' + (dash ? ' stroke-dasharray="' + dash + '"' : "") +
  ' stroke-linecap="round" stroke-linejoin="round"';
const SERIF = "Georgia,serif", SANS = "Helvetica Neue,Arial,sans-serif";
/* A subscript or superscript inside a text string. */
const sub = (s) => '<tspan dy="9" font-size="62%" font-style="normal">' + s + '</tspan><tspan dy="-9">​</tspan>';
const sup = (s) => '<tspan dy="-13" font-size="62%" font-style="normal">' + s + '</tspan><tspan dy="13">​</tspan>';
const up = (s) => '<tspan font-style="normal">' + s + "</tspan>";
const tint = (c, s) => '<tspan fill="' + c + '">' + s + "</tspan>";

let clips = 0;

function paint(picture) {
  const parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720">',
    '<rect width="1280" height="720" fill="' + C.bg + '"/>',
  ];
  const d = {};
  d.raw = (s) => parts.push(s);
  d.fade = (a, fn) => {
    if (a < 0.005) return;
    if (a < 0.995) parts.push('<g opacity="' + fmt(a) + '">');
    fn();
    if (a < 0.995) parts.push("</g>");
  };
  d.move = (dx, dy, s, fn) => {
    parts.push('<g transform="translate(' + fmt(dx) + " " + fmt(dy) + ") scale(" + s.toFixed(5) + ')">');
    fn();
    parts.push("</g>");
  };
  /* Scale about the point (x, y). */
  d.zoom = (x, y, s, fn) => (abs(s - 1) < 1e-4 ? fn() : d.move((1 - s) * x, (1 - s) * y, s, fn));
  d.path = (pts, c = C.slate, w = 3, dash = "", fill = "none") => {
    if (pts.length < 2) return;
    parts.push('<path d="' + join(pts) + (fill === "none" ? "" : " Z") + '" fill="' + fill + '"' + stroke(c, w, dash) + "/>");
  };
  d.line = (x, y, X, Y, c, w, dash) => d.path([[x, y], [X, Y]], c, w, dash);
  d.dot = (x, y, r, c = C.gold, edge = "none", w = 0) => {
    if (r > 0.01) parts.push('<circle cx="' + fmt(x) + '" cy="' + fmt(y) + '" r="' + fmt(r) + '" fill="' + c + '"' +
      (edge === "none" ? "" : stroke(edge, w)) + "/>");
  };
  d.ring = (x, y, r, c = C.slate, w = 2.4, dash = "") => {
    if (r > 0.01) parts.push('<circle cx="' + fmt(x) + '" cy="' + fmt(y) + '" r="' + fmt(r) + '" fill="none"' + stroke(c, w, dash) + "/>");
  };
  /* A measured point: soft halo, dark ring, solid dot. */
  d.mark = (x, y, c = C.gold, r = 10) => {
    d.fade(0.12, () => d.dot(x, y, r * 2.15, c));
    d.dot(x, y, r + 2.4, C.bg);
    d.dot(x, y, r, c);
  };
  d.text = (x, y, v, s = 34, c = C.ink, style = "", anchor = "middle") => {
    parts.push('<text x="' + fmt(x) + '" y="' + fmt(y) + '" fill="' + c + '" font-family="' +
      (style.includes("s") ? SANS : SERIF) + '" font-size="' + fmt(s) + '" text-anchor="' + anchor + '"' +
      (style.includes("i") ? ' font-style="italic"' : "") + (style.includes("b") ? ' font-weight="600"' : "") +
      (style.includes("w") ? ' letter-spacing="2.5"' : "") + ">" + v + "</text>");
  };
  d.arrow = (x, y, X, Y, c = C.slate, w = 3, dash = "", size = 15) => {
    const len = hypot(X - x, Y - y);
    if (len < 1) return;
    const u = (X - x) / len, v = (Y - y) / len, h = min(size, len * 0.55);
    const a = X - u * h, b = Y - v * h;
    if (len > h) d.line(x, y, X - 0.86 * h * u, Y - 0.86 * h * v, c, w, dash);
    d.path([[a - v * 0.42 * h, b + u * 0.42 * h], [X, Y], [a + v * 0.42 * h, b - u * 0.42 * h]], c, 1, "", c);
  };
  d.arc = (x, y, r, a, b, c, w = 3, dash = "") => {
    if (abs(b - a) > 0.001) d.path(locus((t) => polar(x, y, r, lerp(a, b, t)), max(8, Math.ceil(abs(b - a) * 32))), c, w, dash);
  };
  /* A curved arrow along a circle, from angle a to angle b. */
  d.sweep = (x, y, r, a, b, c = C.slate, w = 3, size = 13) => {
    if (abs(b - a) < 0.02) return;
    const s = Math.sign(b - a);
    d.arc(x, y, r, a, b - s * (size * 0.8) / r, c, w);
    const [X, Y] = polar(x, y, r, b);
    const [px, py] = polar(x, y, r, b - s * size / r);
    d.arrow(px, py, X, Y, c, w, "", size);
  };
  d.rect = (x, y, w, h, c = C.slate, sw = 2.4, r = 10, fill = "none", dash = "") =>
    parts.push('<rect x="' + fmt(x) + '" y="' + fmt(y) + '" width="' + fmt(max(0, w)) + '" height="' + fmt(max(0, h)) +
      '" rx="' + r + '" fill="' + fill + '"' + (sw > 0 ? stroke(c, sw, dash) : "") + "/>");
  d.fill = (x, y, w, h, c, r = 3) => d.rect(x, y, w, h, c, 0, r, c);
  /* Draw only inside a rectangle. */
  d.clip = (x, y, w, h, fn) => {
    const id = "clip" + ++clips;
    parts.push('<clipPath id="' + id + '"><rect x="' + fmt(x) + '" y="' + fmt(y) + '" width="' + fmt(w) + '" height="' + fmt(h) + '"/></clipPath><g clip-path="url(#' + id + ')">');
    fn();
    parts.push("</g>");
  };
  /* A compact network: edges first, then open neurons. */
  d.net = (x, y, rx, ry, c, layers = [1, 2, 1], r = 8) => {
    const cols = layers.map((n, i) => Array.from({ length: n }, (_, j) =>
      [x + rx * (2 * i / (layers.length - 1) - 1), y + (n === 1 ? 0 : ry * (2 * j / (n - 1) - 1))]));
    d.fade(0.74, () => cols.slice(1).forEach((col, i) => col.forEach((b) => cols[i].forEach((a) => d.line(...a, ...b, c, max(1.7, r * 0.32))))));
    for (const col of cols) for (const [cx, cy] of col) d.dot(cx, cy, r, C.bg, c, max(2.3, r * 0.32));
  };
  /* A graph of y = f(x) for x in [x0, x1], drawn up to `progress`. `at` maps (x, y) to the canvas. */
  d.plot = (f, x0, x1, at, c = C.blue, w = 5, dash = "", progress = 1, n = 90) => {
    if (progress <= 0.001) return;
    const x2 = lerp(x0, x1, progress);
    d.path(locus((t) => at(lerp(x0, x2, t), f(lerp(x0, x2, t))), n), c, w, dash);
  };
  d.check = (x, y, c = C.green, s = 13, w = 4.5) => d.path([[x - s, y], [x - s * 0.3, y + s * 0.7], [x + s, y - s * 0.75]], c, w);
  d.cross = (x, y, c = C.coral, s = 11, w = 4.5) => { d.line(x - s, y - s, x + s, y + s, c, w); d.line(x - s, y + s, x + s, y - s, c, w); };
  picture(d);
  return parts.join("") + "</svg>";
}

/* Insert drawing made by `picture` on top of an existing frame. */
function over(svg, picture) {
  const layer = paint(picture).replace(/^<svg[^>]*>\s*<rect[^>]*\/>/, "").replace(/<\/svg>$/, "");
  return svg.replace(/<\/svg>\s*$/, layer + "</svg>");
}

module.exports = { paint, over, C, clamp, lerp, ease, ramp, fmt, num, polar, mix, locus, sub, sup, up, tint,
  PI, sin, cos, abs, min, max, hypot, sqrt, atan2 };
