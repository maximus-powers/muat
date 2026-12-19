/* What a behavioral fingerprint is: the readings of a fixed, finite panel of probes,
   for any subject model. Between the probes the readings leave the curve open, up to
   what a slope limit allows. And what a probe reads matters: an output sees only the
   function, an activation can see more. */
"use strict";
const K = require("./kit.js"), V = require("./curves.js");
const { C, clamp, lerp, PI, sin, cos, abs, min } = K;

/* The subject model of the slope boxes, the same curve that opens the wave: never steeper than STEEP. */
const SUBJECT = V.subject;
const STEEP = 3, LO = 0, HI = 1.15;
/* Another subject model, read by the same probes. */
const OTHER = (x) => 0.52 + 0.27 * cos(4.4 * x - 0.9) - 0.1 * sin(9.5 * x + 0.4);
const NETS = [[2, 3, 1], [1, 4, 2, 1]];
const COUNTS = V.probeCounts;                  // probes in the fingerprint, as it grows
const spots = V.probeSites;
const XS = spots(3), YS = XS.map(SUBJECT), BOX = V.envelope(XS, YS, STEEP, LO, HI);

/* Curves through the same three readings, with nothing to hold them between the probes. */
const bend = (k, x) => sin(3 * k * PI * (x - 1 / 6));        // zero at all three probes
const WILD = [
  (x) => SUBJECT(x) - 0.36 * bend(1, x),
  (x) => SUBJECT(x) + 0.22 * bend(1, x) - 0.14 * bend(2, x),
  (x) => SUBJECT(x) + 0.2 * bend(3, x),
];
/* Curves through the same readings that keep to the slope limit: blends of the box edges
   with the subject, and straight lines from reading to reading. */
const straight = (x) => {
  const i = x < XS[1] ? 0 : 1, t = clamp((x - XS[i]) / (XS[i + 1] - XS[i]));
  return lerp(YS[i], YS[i + 1], t);
};
const TAME = [(x) => 0.62 * BOX.upper(x) + 0.38 * SUBJECT(x), (x) => 0.6 * BOX.lower(x) + 0.4 * SUBJECT(x), straight];
/* The slope limit drawn at each probe: four edges, as steep as allowed. Each runs until it
   meets a neighbour's edge or the border of the picture, and there the cones close into boxes. */
const REACH = XS.map((x, i) => [-1, 1].map((side) => [-1, 1].map((rise) => {
  const edge = rise > 0 ? BOX.upper : BOX.lower, on = (r) => x + side * r >= 0 && x + side * r <= 1 && abs(YS[i] + rise * STEEP * r - edge(x + side * r)) < 1e-6;
  let r = 0;
  while (r < 0.5 && on(r + 0.002)) r += 0.002;
  return r;
})));

/* The readings of many probes as a row of thin bars. */
function comb(d, x, y, h, vals, a) {
  const wide = 190, step = wide / vals.length, w = min(12, step * 0.6);
  d.fade(a, () => {
    d.line(x - wide / 2 - 6, y, x + wide / 2 + 6, y, C.slate, 2.2);
    vals.forEach((v, i) => d.fill(x - wide / 2 + (i + 0.5) * step - w / 2, y - h * v, w, h * v, C.gold, 2));
  });
}

/* 1, 1.5: subject model, probe, panel, fingerprint. Then what the fingerprint leaves open. */
function what(d, s) {
  const open = s.in(1.5, 0.8);                               // the curve takes the stage for the boxes
  const P = V.shift(V.panel(330, 220, 470, 250, 0, 1, LO, HI), V.panel(110, 150, 720, 350, 0, 1, LO, HI), open);
  const mid = P.left + P.width / 2, BX = 1040, BY = 470;
  const other = s.on(1, "for any subject model", 0.7), f = (x) => lerp(OTHER(x), SUBJECT(x), other);
  const model = s.on(1, "A subject model is an architecture", 0.5), full = s.on(1, "together with its weights", 0.5);
  const one = s.on(1, "A probe is a fixed measurement", 0.6), number = s.on(1, "returns one number", 0.5);
  const panel = s.on(1, "Choose a finite panel of probes", 0.7), list = s.on(1, "the list of their readings is the behavioral fingerprint", 0.7);
  const ask = s.on(1.5, "What does a fingerprint leave open", 0.5), wild = s.on(1.5, "Between the probes", 0.8);
  const steep = s.on(1.5, "But suppose we know how steep", 0.9), inside = s.on(1.5, "Then every model with this fingerprint", 0.8);
  const kept = s.on(1.5, "has to stay inside these boxes", 0.6), more = 3 * s.on(1.5, "Add probes", 1.58);
  const shown = (i) => clamp(1 - abs(more - i));             // nested probe panels

  /* the subject model: an architecture with its weights, and the curve of its answers */
  d.fade(model * (1 - open), () => {
    NETS.forEach((layers, i) => d.fade(i ? other : 1 - other, () => d.net(180, 345, 84, 68, C.blue, layers, 8.5)));
    d.text(180, 232, "subject model", 30, C.blue, "i");
    d.fade(1 - full, () => d.text(180, 466, "architecture", 27, C.slate, "i"));
    d.fade(full, () => {
      d.text(180, 466, "architecture + weights", 27, C.slate, "i");
      d.arrow(280, 345, 316, 345, C.slate, 3);
    });
  });
  d.fade(full * (1 - open), () => d.text(mid, P.top - 22, "its answer to every input", 27, C.blue, "i"));
  d.fade(open, () => d.text(mid, P.top - 22, "subject model", 30, C.blue, "i"));
  d.fade(Math.max(full, open), () => V.axis(d, P));

  /* 1.5: the boxes, the slope limit that draws them, and the curves they rule in and out */
  if (s.from(1.5)) {
    COUNTS.forEach((n, i) => V.boxes(d, P, spots(n), spots(n).map(SUBJECT), STEEP, inside * shown(i), { lo: LO, hi: HI }));
    d.fade(steep, () => {
      d.text(BX, 95, "0 ≤ y ≤ 1.15", 25, C.pale, "s");
      d.text(BX, 140, "maximum slope", 27, C.pale, "i");
      d.text(BX, 181, "|Δy| ≤ 3 |Δx|", 32, C.gold, "s");
    });
    d.fade(0.9 * steep * (1 - inside), () => XS.forEach((x, i) => [-1, 1].forEach((side, a) => [-1, 1].forEach((rise, b) => {
      const r = min(REACH[i][a][b], 0.2 * steep);
      d.line(...P.at(x, YS[i]), ...P.at(x + side * r, YS[i] + rise * STEEP * r), C.gold, 2.4);
    }))));
    WILD.forEach((g, i) => d.fade(0.8 * wild * (1 - inside), () => V.graph(d, P, g, C.blue, 3, "", { progress: clamp(wild * 1.6 - i * 0.3) })));
    TAME.forEach((g) => d.fade(0.7 * inside * shown(0), () => V.graph(d, P, g, C.blue, 3)));
    d.fade(ask * (1 - wild), () => [[1 / 3, 0.95], [2 / 3, 0.66]].forEach(([x, y]) => d.text(...P.at(x, y), "?", 46, C.coral)));
  }
  /* between the probes the fingerprint cannot see the subject's own curve */
  d.fade(1 - 0.6 * wild * (1 - inside), () => V.graph(d, P, f, C.blue, 5, "", { progress: s.on(1, "together with its weights", 1.2) }));

  /* the probes: fixed inputs, each returning one number */
  XS.forEach((x, i) => {
    const a = i ? clamp(panel * 2 - (i - 1) * 0.7) : one, [px] = P.at(x, 0);
    V.probe(d, P, x, f(x), a * shown(0), { grow: a });
    d.fade(a * (1 - open), () => {
      d.text(px, P.base + 38, "probe " + (i + 1), 26, C.gold, "i");
      d.fade(i ? 1 : number, () => d.text(px, P.base + 78, f(x).toFixed(2), 32, C.gold, "s"));
    });
  });
  if (s.from(1.5)) COUNTS.forEach((n, i) => {
    if (i) spots(n).forEach((x) => V.probe(d, P, x, SUBJECT(x), shown(i), { r: n > 12 ? 4.5 : n > 6 ? 6 : 8, stem: n > 12 ? 0.4 : n > 6 ? 0.6 : 1 }));
  });
  d.fade(panel * (1 - open), () => d.text(mid, P.base + 126, "a finite panel of probes", 27, C.gold, "i"));

  /* the fingerprint: the row of readings */
  d.fade(list * (1 - open), () => d.arrow(826, 345, 884, 345, C.slate, 3));
  V.bars(d, BX, BY, XS.map(f), list * shown(0), { h: 210, gap: 84 });
  COUNTS.forEach((n, i) => { if (i) comb(d, BX, BY, 210, spots(n).map(SUBJECT), shown(i)); });
  d.fade(list, () => d.text(BX, BY + 98, "behavioral fingerprint", 32, C.gold, "i"));
  COUNTS.forEach((n, i) => d.fade(i === Math.round(more) ? open : 0, () => d.text(BX, BY + 142, n + " probes", 27, C.gold, "i")));

  /* 1.5: one line under the curve says what the picture has just shown */
  const say = (a, text, c) => d.fade(a, () => d.text(mid, P.bottom + 58, text, 28, c, "i"));
  say(wild * (1 - steep), "other curves fit the same readings", C.slate);
  say(steep * (1 - inside), "a limit on how steep the curve can be", C.gold);
  say(kept * (1 - clamp(more)), "every model with this fingerprint stays inside the boxes", C.pale);
  say(clamp(more), "more probes, smaller boxes", C.pale);
}

/* 2: two subject models with one function. Their outputs agree, their activations do not. */
function reads(d, s) {
  const TH = 60, out = s.on(2, "An output depends only on the function", 0.6), act = s.on(2, "An activation can tell apart", 0.6);
  const told = s.on(2, "the way it told a hidden curve", 0.6);
  const pair = (vals, write) => "( " + vals.map(write).join(" ,  ") + " )";
  d.text(640, 70, "two subject models, the same function", 30, C.blue, "i");
  const panels = [
    { left: 110, way: 1, name: "a hidden curve" },
    { left: 730, way: -1, name: "its upside-down copy" },
  ];
  panels.forEach(({ left, way, name }) => {
    const H = V.wavePanel(left, 140, 440, 160, -1.15, 1.15), O = V.wavePanel(left, 384, 440, 116), x = left + 220;
    V.axis(d, H, { ticks: V.DEGREES, labels: false, levels: [[1, "+1"], [0, "0"], [-1, "−1"]] });
    V.axis(d, O, { ticks: V.DEGREES, levels: [[1, "1"], [0, "0"]] });
    V.halves(d, H, TH, C.blue, told, way);
    V.halves(d, O, TH, C.blue, told, way, true);
    V.graph(d, H, V.hidden(TH, way), C.blue, 5);
    V.graph(d, O, V.wave(TH), C.blue, 5.5);
    d.text(x, 118, name, 27, C.blue, "i");
    V.PROBES.forEach((p) => {
      V.probe(d, O, p, V.wave(TH)(p), out, { r: 7 });
      V.probe(d, H, p, V.hidden(TH, way)(p), act, { r: 7 });
    });
    d.fade(out, () => d.text(x, 580, pair(V.outputs(TH), (v) => v.toFixed(2)), 28, C.gold, "s"));
    d.fade(act, () => d.text(x, 348, pair(V.activations(TH), (v) => V.signed(way * v)), 28, C.gold, "s"));
  });
  d.fade(out, () => d.text(640, 586, "=", 50, C.gold, "s"));
  d.fade(act, () => d.text(640, 354, "≠", 50, C.coral, "s"));
  d.fade(out * (1 - act), () => d.text(640, 644, "their outputs are the same", 30, C.gold, "i"));
  d.fade(act, () => d.text(640, 644, "their activations have opposite signs", 30, C.gold, "i"));
}

module.exports = { shots: [{ cues: [1, 1.5], draw: what }, { cues: [2], draw: reads }] };
