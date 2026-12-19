/* Curves: every model in the film is the graph of its answers over its inputs.
   A panel is a patch of the canvas with an input axis and a value axis. Probes are
   gold pins on a curve, and a fingerprint is the row of their readings. The boxes
   between probes hold every curve that fits the readings under a slope limit. */
"use strict";
const K = require("./kit.js");
const { C, clamp, lerp, ease, num, locus, PI, sin, cos, abs, min, max } = K;

const rad = (deg) => (deg * PI) / 180;

/* Inputs x0..x1 run left to right, values y0..y1 bottom to top. `base` is the height of value zero. */
function panel(left, top, width, height, x0, x1, y0, y1) {
  const at = (x, y) => [left + (width * (x - x0)) / (x1 - x0), top + (height * (y1 - y)) / (y1 - y0)];
  return { left, top, width, height, x0, x1, y0, y1, at, right: left + width, bottom: top + height, base: at(0, 0)[1] };
}
/* A panel part of the way from A to B, with the ranges of A. */
const shift = (A, B, t) =>
  panel(lerp(A.left, B.left, t), lerp(A.top, B.top, t), lerp(A.width, B.width, t), lerp(A.height, B.height, t), A.x0, A.x1, A.y0, A.y1);

/* The input axis at value zero. `o.ticks` are [x, label], `o.levels` are [value, label] on the left. */
function axis(d, P, o = {}) {
  const c = o.c || C.slate, size = o.size || 24;
  d.fade(0.72, () => {
    d.line(P.left, P.base, P.right, P.base, c, 2.2);
    for (const [x] of o.ticks || []) d.line(P.at(x, 0)[0], P.base - 6, P.at(x, 0)[0], P.base + 6, c, 2.2);
  });
  d.fade(0.5, () => { for (const [v] of o.levels || []) if (v !== 0) d.line(P.left, P.at(0, v)[1], P.right, P.at(0, v)[1], c, 1.5, "3 9"); });
  if (o.labels !== false) for (const [x, name] of o.ticks || []) if (name) d.text(P.at(x, 0)[0], max(P.bottom, P.base) + size + 10, name, size, c, "s");
  for (const [v, name] of o.levels || []) if (name) d.text(P.left - 14, P.at(0, v)[1] + size * 0.36, name, size, c, "s", "end");
}

/* The graph of f across a panel, or from `o.from` to `o.to`, drawn up to `o.progress`. */
function graph(d, P, f, c = C.blue, w = 5, dash = "", o = {}) {
  d.plot(f, o.from == null ? P.x0 : o.from, o.to == null ? P.x1 : o.to, P.at, c, w, dash, o.progress == null ? 1 : o.progress, o.n || 140);
}

/* The region between the graphs of f and g. */
function region(d, P, f, g, c, a = 0.22, o = {}) {
  const from = o.from == null ? P.x0 : o.from, to = o.to == null ? P.x1 : o.to, n = o.n || 120;
  if (a < 0.005 || to - from < 1e-9) return;
  const over = locus((t) => P.at(lerp(from, to, t), f(lerp(from, to, t))), n);
  const back = locus((t) => P.at(lerp(to, from, t), g(lerp(to, from, t))), n);
  d.fade(a, () => d.path(over.concat(back), c, 0.01, "", c));
}

/* A probe at input x that reads the value y: a dashed stem from the axis and a gold mark.
   `o.grow` raises the stem, `o.stem` dims it (for many probes), `o.r` sizes the mark. */
function probe(d, P, x, y, a = 1, o = {}) {
  if (a < 0.005) return;
  const [px, py] = P.at(x, y), grow = o.grow == null ? 1 : o.grow;
  d.fade(0.8 * a * (o.stem == null ? 1 : o.stem), () => d.line(px, P.base, px, lerp(P.base, py, grow), o.c || C.gold, 2.4, "7 7"));
  d.fade(a * clamp(grow * 3 - 2), () => d.mark(px, py, o.c || C.gold, o.r || 8));
}

/* Each denser panel preserves the previous readings. First add both endpoints
   and the missing sixths, then bisect each interval twice. */
const subject = x => 0.56 + 0.24 * sin(6.2 * x + 0.5) + 0.09 * sin(13 * x + 1.1);
const probeCounts = [3, 7, 13, 25];
const probeSites = (n) => n === 3 ? [1 / 6, 1 / 2, 5 / 6] : Array.from({length: n}, (_, i) => i / (n - 1));

/* The lowest and highest value at x of any curve through the points that is never steeper than L. */
function envelope(xs, ys, L, lo = -Infinity, hi = Infinity) {
  return {
    lower: (x) => max(lo, ...xs.map((p, i) => ys[i] - L * abs(x - p))),
    upper: (x) => min(hi, ...xs.map((p, i) => ys[i] + L * abs(x - p))),
  };
}
/* The boxes between probes: every curve with these readings and this slope limit runs inside them. */
function boxes(d, P, xs, ys, L, a = 1, o = {}) {
  const E = envelope(xs, ys, L, o.lo, o.hi), c = o.c || C.gold, span = { from: o.from, to: o.to, n: o.n || 360 };
  if (a < 0.005) return E;
  region(d, P, E.upper, E.lower, c, (o.fill == null ? 0.2 : o.fill) * a, span);
  d.fade(0.8 * a, () => { graph(d, P, E.upper, c, 1.8, "", span); graph(d, P, E.lower, c, 1.8, "", span); });
  return E;
}

/* A fingerprint as a row of readings, one gold bar for each probe. `o.signed` puts zero in the
   middle of the scale, `o.ghost` marks earlier readings, `o.h` is the height of the value one. */
function bars(d, x, y, vals, a = 1, o = {}) {
  const h = o.h || 150, gap = o.gap || 90, signed = !!o.signed, c = o.c || C.gold;
  d.fade(a, () => vals.forEach((v, i) => {
    const bx = x + (i - (vals.length - 1) / 2) * gap, low = signed ? y + h : y, vy = y - h * max(-1, min(1, v));
    d.line(bx, low, bx, y - h, C.slate, 2.2);
    for (const yy of signed ? [y - h, y, low] : [y - h, y]) d.line(bx - 8, yy, bx + 8, yy, C.slate, 2.2);
    if (abs(vy - y) > 0.6) d.fill(bx - 7, min(vy, y), 14, abs(vy - y), c, 4);
    if (o.ghost) d.fade(0.8, () => d.line(bx - 17, y - h * o.ghost[i], bx + 17, y - h * o.ghost[i], c, 2.2, "4 5"));
    d.dot(bx, vy, 8.5, C.bg);
    d.dot(bx, vy, 6, c);
    if (o.values !== false) d.text(bx, low + 38, o.format ? o.format(v) : num(v), o.size || 27, c, "s");
  }));
}

/* A value written with its sign. */
const signed = (v, places = 2) => (v < -0.5 * 10 ** -places ? "−" : "+") + abs(v).toFixed(places);

/* ---- the wave: a subject model whose input is an angle and whose output is a hidden value squared ---- */

/* The window of angles a wave panel shows, a little more than one full turn, and its ticks. */
const TURN = [-30, 390];
const DEGREES = [[0, "0°"], [90, "90°"], [180, "180°"], [270, "270°"], [360, "360°"]];
const wavePanel = (left, top, width, height, y0 = 0, y1 = 1) => panel(left, top, width, height, TURN[0], TURN[1], y0, y1);
/* The hidden curve of a unit whose positive peak sits at the angle th, and the output curve it gives. */
const hidden = (th, size = 1) => (x) => size * cos(rad(x - th));
const wave = (th, size = 1) => (x) => size * cos(rad(x - th)) ** 2;
/* Every copy of the angle x that the window shows. */
const turns = (x) => [-720, -360, 0, 360, 720].map((k) => x + k).filter((v) => v >= TURN[0] && v <= TURN[1]);
/* The two probes of the paper's example, and what each fingerprint reads there. */
const PROBES = [0, 45];
const outputs = (th) => PROBES.map((p) => wave(th)(p));
const activations = (th) => PROBES.map((p) => hidden(th)(p));

/* The two halves of a hidden curve: where it is positive tinted `c`, where it is negative grey.
   With `squared`, the same split on the output curve: one hump comes from each half. */
function halves(d, P, th, c, a = 1, size = 1, squared = false) {
  if (a < 0.005) return;
  const hid = hidden(th, size), f = squared ? (x) => hid(x) ** 2 : hid;
  region(d, P, (x) => (hid(x) > 0 ? f(x) : 0), () => 0, c, 0.24 * a);
  region(d, P, (x) => (hid(x) < 0 ? f(x) : 0), () => 0, C.slate, 0.3 * a);
}
/* Plus and minus signs on the two halves of a hidden curve. */
function signs(d, H, th, c, a = 1, size = 1) {
  if (a < 0.005 || abs(size) < 0.02) return;
  const up = size > 0 ? th : th + 180;
  d.fade(a * clamp(abs(size) * 4), () => {
    for (const x of turns(up)) d.text(H.at(x, 0)[0], H.at(0, 0.36)[1] + 12, "+", 34, c, "sb");
    for (const x of turns(up + 180)) d.text(H.at(x, 0)[0], H.at(0, -0.36)[1] + 12, "−", 34, C.pale, "sb");
  });
}

/* The wave as a small picture, for the places where the film comes back to it: the subject's
   curve over one turn, with its two probes unless `o.probes` is false. Returns the panel. */
function waveCard(d, left, top, width, height, th, a = 1, o = {}) {
  const O = wavePanel(left, top, width, height);
  if (a < 0.005) return O;
  d.fade(a, () => {
    axis(d, O, { ticks: o.ticks === false ? [] : DEGREES, levels: [[1, ""]], size: o.size || 24 });
    graph(d, O, wave(th), o.c || C.blue, o.w || 5);
    if (o.probes !== false) PROBES.forEach((p) => probe(d, O, p, wave(th)(p), 1, { r: o.r || 7 }));
  });
  return O;
}
/* The same for a hidden curve, on a scale from −1 to 1. `o.twin` shows its upside-down copy, dashed. */
function hiddenCard(d, left, top, width, height, th, a = 1, o = {}) {
  const H = wavePanel(left, top, width, height, -1.15, 1.15);
  if (a < 0.005) return H;
  d.fade(a, () => {
    axis(d, H, { ticks: o.ticks ? DEGREES : [], levels: [[1, ""], [-1, ""]], size: o.size || 24 });
    if (o.twin) d.fade(o.twin, () => graph(d, H, hidden(th + 180), o.c || C.violet, 3, "10 9"));
    graph(d, H, hidden(th, o.height == null ? 1 : o.height), o.c || C.violet, o.w || 5);
  });
  return H;
}

module.exports = { subject, probeSites, probeCounts, rad, panel, shift, axis, graph, region, probe, envelope, boxes, bars, signed,
  TURN, DEGREES, wavePanel, hidden, wave, turns, PROBES, outputs, activations, halves, signs, waveCard, hiddenCard };
