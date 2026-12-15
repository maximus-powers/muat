/* The wave, after the opening. The subject model's curve is a wave over an angle:
   a hidden value, squared. A fingerprint of two outputs settles the whole curve and
   still leaves no continuous way to write the weights of one hidden unit, because the
   hidden curve has to turn upside down when the wave slides over by one hump.
   Two repairs: a second hidden unit, or a fingerprint of signed activations. */
"use strict";
const K = require("./kit.js"), W = require("./symbols.js"), V = require("./curves.js");
const { C, clamp, lerp, ease, num, PI, sin, cos, abs, sub, sup, tint } = K;
const { rad, hidden, wave, PROBES, outputs, activations } = V;

const TH0 = 60;                                 // where the marked peak of the subject's curve starts, in degrees
const lag = (q) => q * (1 - q) ** 2;            // how far a rule that must come home lets its hidden curve travel, in humps
const QS = 0.597;                               // the moment that hidden curve reads zero under the mark
const WIDE = V.wavePanel(295, 250, 690, 230), LEFT = V.wavePanel(96, 250, 690, 230);
const OUT = V.wavePanel(96, 430, 690, 140), HID = V.wavePanel(96, 110, 690, 230, -1.15, 1.15);
const RIGHT = 1030;                             // the middle of the right column

/* 37: boxes close on the subject's curve, and a hypernetwork is asked to follow it. */
const SUBJECT = V.subject;
const STEEP = 3;                                // the curve above is never steeper than this
const COUNTS = V.probeCounts;                  // probes in the fingerprint, as it grows
function bridge(d, s) {
  const move = s.on(37, "A neural network can follow any curve", 0.9);
  const A = V.shift(V.panel(300, 170, 680, 350, 0, 1, 0, 1.15), V.panel(80, 240, 400, 250, 0, 1, 0, 1.15), move);
  const B = V.panel(800, 240, 400, 250, 0, 1, 0, 1.15), mid = A.left + A.width / 2;
  const more = 3 * s.on(37, "Suppose the fingerprint pins down", 4.2);      // preserve the old probes as new ones appear
  const shown = (i) => clamp(1 - abs(more - i));
  V.axis(d, A);
  COUNTS.forEach((n, i) => {
    const xs = V.probeSites(n);
    V.boxes(d, A, xs, xs.map(SUBJECT), STEEP, shown(i), { lo: 0, hi: 1.15 });
  });
  V.graph(d, A, SUBJECT, C.blue, 5);
  COUNTS.forEach((n, i) => {
    for (const x of V.probeSites(n)) V.probe(d, A, x, SUBJECT(x), shown(i), { r: n > 12 ? 4.5 : n > 6 ? 6 : 8, stem: n > 12 ? 0.4 : n > 6 ? 0.6 : 1 });
    d.fade((i === Math.round(more) ? 1 - move : 0), () => d.text(mid, A.bottom + 52, "fingerprint: " + n + " probes", 30, C.gold, "i"));
  });
  d.fade(move, () => d.text(mid, A.bottom + 52, "fingerprint", 30, C.gold, "i"));
  d.text(mid, A.top - 22, "subject model", 30, C.blue, "i");
  /* what three probes leave open, and what twenty-five do */
  const open = clamp(1 - more * 1.6) * (1 - move);
  d.fade(open, () => {
    d.text(A.at(1 / 3, 0)[0], A.at(0, 0.93)[1], "?", 46, C.coral);
    d.text(mid, A.bottom + 100, "which curve passes through these readings?", 28, C.slate, "i");
  });
  d.fade(clamp(more - 2) * (1 - move), () => d.text(mid, A.bottom + 100, "in the limit, the whole curve", 28, C.pale, "i"));
  d.fade(s.on(37, "A neural network can follow any curve", 0.6), () => d.text(640, 606, "a network approximates a continuous function", 30, C.blue, "i"));
  const go = s.on(37, "Surely a hypernetwork", 1.6);
  d.fade(clamp(go * 3), () => d.arrow(506, 365, 506 + 70 * clamp(go * 3), 365, C.slate, 3));
  d.fade(clamp(go * 3 - 0.8), () => {
    W.hyper(d, 640, 365, 1.15);
    d.text(640, 456, "hypernetwork", 30, C.green, "i");
  });
  d.fade(clamp(go * 3 - 1.5), () => d.arrow(704, 365, 704 + 70 * clamp(go * 3 - 1.5), 365, C.slate, 3));
  d.fade(clamp(go * 3 - 2), () => {
    V.axis(d, B);
    d.fade(0.55, () => V.graph(d, B, SUBJECT, C.blue, 5));
    // ReLU interpolation using the sampled heights as knots.
    const sites = V.probeSites(COUNTS.at(-1));
    const copy = (x) => {
      const i = Math.min(sites.length - 2, Math.floor(x * (sites.length - 1)));
      return lerp(SUBJECT(sites[i]), SUBJECT(sites[i + 1]), (x - sites[i]) / (sites[i + 1] - sites[i]));
    };
    V.graph(d, B, copy, C.violet, 4, "13 11", { n: 144, progress: clamp(go * 3 - 2) });
    d.text(1000, 218, "output model", 30, C.violet, "i");
    d.text(640, 652, "can a hypernetwork learn to copy the network?", 30, C.green, "i");
  });
}

/* Where the wave is, in degrees, and how far the marked slide has gone, at this moment. */
function moment(s) {
  const replay = ease(s.run(47, "The mark ends up", "With no jump allowed"));
  const q = s.from(48) ? lerp(1, QS, s.in(48, 0.9)) : replay;
  let th = TH0 + 50 * sin(2 * PI * s.run(39, "All that changes", null));
  th += 180 * ease(s.run(41, "Slide it over", "and it's the same curve"));
  th += 60 * ease(s.run(44, "Now slide", "Where will it be")) + 120 * ease(s.run(45, null, "Same fingerprint"));
  if (s.from(47)) th = TH0 + 180 * q;                        // the same slide again, with one peak marked
  if (s.from(50)) {
    th = lerp(TH0 + 180 * QS, TH0, s.in(50, 1.0)) - 25 * ease(s.run(51, "The first unit's share", null))
      + 55 * ease(s.run(52, "As the wave slides", "and grows back")) + 50 * ease(s.run(52, "and grows back", "Nothing jumps"))
      + 100 * ease(s.cue(53));
  }
  const again = ease(s.run(57, "Replay the slide", "The fingerprint of activations"));
  if (s.from(54)) th = TH0 + 180 * again;                    // from 54 the subject model's own hidden curve shows
  return { th, q, replay, again };
}

function waveShot(d, s) {
  const { th, q, replay, again } = moment(s);
  const f = wave(th);
  const split = s.on(42, "Inside, a hidden unit", 0.8);       // the output panel makes room for the hidden one
  const O = split > 0 ? V.shift(LEFT, OUT, split) : V.shift(WIDE, LEFT, s.in(40, 0.8)), H = HID;
  const out54 = 1 - s.in(54, 0.5);                            // the first repair steps aside
  const leave = s.in(58, 0.6), stage = (1 - leave) * s.in(38, 0.6);
  const mid = (P, x) => P.at(x, 0)[0];
  /* the output model's one hidden curve: it follows the wave until 47, then has to come home */
  const al = TH0 + 180 * lag(q), single = s.from(47) ? al : th;

  d.fade(stage, () => {
    /* ---- the two panels ---- */
    V.axis(d, O, { ticks: V.DEGREES, levels: [[1, "1"], [0, "0"]] });
    d.fade(s.on(38, "Its input is an angle", 0.5) * (1 - s.in(40, 0.4)), () => d.text(O.left + O.width / 2, O.bottom + 84, "the input, an angle", 28, C.slate, "i"));
    d.fade(split, () => V.axis(d, H, { ticks: V.DEGREES, labels: false, levels: [[1, "+1"], [0, "0"], [-1, "−1"]] }));
    d.fade(s.in(38, 0.5) * (1 - split), () => d.text(O.left + 4, O.top - 34, "subject model", 30, C.blue, "i", "start"));

    /* 39: one family, the same wave at every position */
    const fam = s.on(39, "Every model in this family", 0.6) * (1 - s.in(40, 0.5));
    for (const t of [-45, 15, 105]) d.fade(0.24 * fam, () => V.graph(d, O, wave(t), C.blue, 3));
    d.fade(fam, () => d.text(640, 618, "one family: the same wave, wherever it sits", 28, C.slate, "i"));

    /* 54 to 57: the subject model's own hidden curve. Upside down, it gives the same outputs. */
    const own = s.on(54, "Look inside the subject model", 0.7);
    const flip = s.on(55, "Squaring it erases the sign", 0.8) * (1 - s.on(55, "That's why", 0.8)), side = lerp(1, -1, flip);
    const tell = (s.on(55, "the difference between the two humps", 0.5) * (1 - s.in(56, 0.4)) + s.on(56, "This fingerprint knows which hump", 0.5)) * (1 - 0.6 * s.in(57, 0.5));
    if (own > 0) {
      V.halves(d, H, th, C.blue, own * tell, side);
      V.halves(d, O, th, C.blue, own * tell, side, true);
    }

    /* 42 to 49: one hidden unit. One hump comes from its positive half, the other from its negative half. */
    const one = s.on(42, "turns the input into a hidden curve", 0.9) * (1 - s.in(50, 0.5));
    const half = s.on(42, "positive for half the turn", 0.5) * (1 - s.in(47, 0.5)) * (1 - s.in(50, 0.5));
    if (half > 0) {
      V.halves(d, H, single, C.violet, half);
      V.halves(d, O, single, C.violet, half * s.on(42, "So one hump comes from the positive half", 0.6), 1, true);
    }

    /* 50 to 53: two hidden units share the subject's curve between them */
    const pair = s.on(50, "two hidden units", 0.7) * out54, a1 = cos(rad(th)), a2 = sin(rad(th));
    if (pair > 0) {
      V.region(d, O, (x) => a1 * a1 * f(x), () => 0, C.violet, 0.5 * pair);
      V.region(d, O, f, (x) => a1 * a1 * f(x), C.rose, 0.42 * pair);
    }

    /* ---- the subject's curve, and its starting place while it slides ---- */
    const home = s.is(41) ? 1 - s.on(41, "with the same fingerprint", 0.5) : s.is(44) || s.is(45) ? 1 : s.is(46) ? 1 - s.in(46, 0.5) : s.is(57) ? 1 : 0;
    d.fade(0.5 * home, () => V.graph(d, O, wave(TH0), C.blue, 2.6, "7 8"));
    V.graph(d, O, f, C.blue, 6, "", { progress: s.on(38, "its curve is a wave", 1.5) });
    d.fade(s.on(41, "and it's the same curve", 0.5) * (1 - s.in(42, 0.4)), () => d.text(O.left + O.width / 2, O.top - 34, "the same curve", 28, C.pale, "i"));

    /* 40, 41: two probes read the height of the curve. One height leaves a mirror image. */
    const grow = s.on(40, "Now fix two probes", 1.0), pins = grow * (1 - s.on(42, "Inside, a hidden unit", 0.5));
    if (pins > 0) {
      const twin = s.on(40, "One height leaves two candidate waves", 0.5) * (1 - s.on(40, "and the second picks between them", 0.7));
      d.fade(0.85 * twin * pins, () => V.graph(d, O, wave(-th), C.blue, 4, "12 11"));
      PROBES.forEach((p, i) => {
        const a = pins * (i ? 1 - 0.8 * twin : 1), [px, py] = O.at(p, f(p));
        V.probe(d, O, p, f(p), a, { grow: clamp(grow * 2 - i * 0.8) });
        d.fade(a * clamp(grow * 2 - i * 0.8 - 0.6), () => d.text(px - 16, py - (i ? 8 : 14), num(f(p)), 27, C.gold, "s", "end"));
      });
      d.fade(pins * s.on(40, "forty-five degrees apart", 0.4) * (1 - s.on(40, "One height leaves two candidate waves", 0.4)), () => {
        const y = O.base + 62;
        d.line(mid(O, 0), y, mid(O, 45), y, C.gold, 2.4);
        for (const p of PROBES) d.line(mid(O, p), y - 7, mid(O, p), y + 7, C.gold, 2.4);
        d.text(mid(O, 22.5), y + 34, "45°", 26, C.gold, "s");
      });
    }

    /* ---- hidden curves ---- */
    d.fade(own, () => V.graph(d, H, hidden(th, side), C.blue, 5));
    if (one > 0 && !s.from(47)) {
      const other = s.on(43, "Either hump can be the positive one", 0.6) * (1 - s.on(43, "only has to pick one", 0.6));
      const same = s.on(45, "the very same weights", 0.6);
      d.fade(0.8 * one * other, () => V.graph(d, H, hidden(th + 180), C.violet, 3.5, "10 9"));
      d.fade(one * same, () => V.graph(d, H, hidden(TH0 + 180), C.violet, 3.5, "10 9"));
      V.graph(d, H, hidden(th), C.violet, 5, "", { progress: one });
      d.fade(one * same, () => d.text(mid(H, TH0 + 180) + 22, H.top - 16, "the very same weights", 27, C.violet, "i"));
      d.fade(one * s.on(46, "a hidden curve that followed", 0.6), () => d.text(mid(H, TH0) - 10, H.top - 16, "the one that followed", 27, C.violet, "i"));
      d.fade(s.on(46, "It can't do both", 0.4), () => d.text(mid(H, TH0 + 90) + 2, H.top - 12, "≠", 38, C.coral, "s"));
    }
    if (s.from(47)) {
      /* the replay starts from the curve that followed: its peak is under the marked peak */
      d.fade(one * (1 - s.in(47, 0.6)), () => V.graph(d, H, hidden(TH0 + 180), C.violet, 3.5, "10 9"));
      d.fade(one, () => V.graph(d, H, hidden(al), C.violet, 5));
    }
    V.signs(d, H, single, C.violet, half * (1 - s.in(44, 0.5)));
    if (pair > 0) d.fade(pair, () => {
      V.graph(d, H, hidden(th, a2), C.rose, 3.5);
      V.graph(d, H, hidden(th, a1), C.violet, 5.5);
      V.signs(d, H, th, C.violet, s.in(52, 0.5), a1);
    });
    const give = s.on(56, "hand the subject's hidden curve", 0.7);
    d.fade(give, () => V.graph(d, H, hidden(th), C.violet, 3.5, "10 9"));
    const title = (a, text, c) => d.fade(a, () => d.text(H.left + 4, H.top - 16, text, 27, c, "i", "start"));
    title(one * (1 - s.on(45, "the very same weights", 0.4)), "the output model's hidden curve", C.violet);
    title(s.in(47, 0.6) * (1 - s.in(50, 0.4)), "the output model's hidden curve", C.violet);
    title(pair, "two hidden curves", C.violet);
    title(own * (1 - give), "inside the subject model: its hidden curve", C.blue);
    title(give, "the output model takes the same hidden curve", C.violet);

    /* ---- the output model's own curve ---- */
    const sq = s.on(42, "The output is the hidden value, squared", 0.8) * (1 - s.in(50, 0.5));
    d.fade(sq, () => V.graph(d, O, wave(single), C.violet, 3.5, "10 9"));
    if (pair > 0) d.fade(pair, () => V.graph(d, O, (x) => a1 * a1 * f(x), C.violet, 2.6));
    d.fade(give, () => V.graph(d, O, f, C.violet, 3.5, "10 9"));
    const key = split * (1 - s.in(54, 0.4)) + give;
    d.fade(split, () => {
      d.line(110, 652, 160, 652, C.blue, 6);
      d.text(174, 661, "subject model", 26, C.blue, "i", "start");
    });
    d.fade(key * (1 - pair), () => {
      d.line(420, 652, 470, 652, C.violet, 3.5, "10 9");
      d.text(484, 661, "output model", 26, C.violet, "i", "start");
    });
    d.fade(pair, () => {
      d.fill(420, 641, 22, 22, C.violet, 4);
      d.text(450, 661, "unit 1", 26, C.violet, "i", "start");
      d.fill(560, 641, 22, 22, C.rose, 4);
      d.text(590, 661, "unit 2", 26, C.rose, "i", "start");
    });

    /* ---- the marked peak: 47 to 49, and again in 52, 53 and 57 ---- */
    const mark = s.on(47, "Mark one peak", 0.4) * (1 - s.in(50, 0.5)) + s.in(52, 0.5) * out54 + s.in(57, 0.5);
    if (mark > 0) d.fade(mark, () => {
      const v = s.from(54) ? 1 : s.from(50) ? a1 : cos(rad(th - al)), c = s.from(54) ? C.blue : C.violet;
      const [x, top] = O.at(th, 1), [, hy] = H.at(th, v);
      d.fade(0.5, () => d.line(x, top, x, Math.min(hy, H.base), C.ink, 1.8, "3 7"));
      if (abs(hy - H.base) > 1) d.line(x, H.base, x, hy, c, 7);
      d.dot(x, hy, 9.5, C.bg);
      d.dot(x, hy, 7, c);
      d.mark(x, top, C.ink, 8);
      if (s.k <= 49) {
        const start = s.on(47, "the hidden curve starts at plus one", 0.3) * clamp(1 - q * 9) * (s.is(47) ? 1 : 0);
        const end = clamp((q - 0.9) * 10) * (s.is(47) ? 1 : 0), zero = s.on(48, "reads zero under the mark", 0.4);
        d.fade(start, () => d.text(x + 18, hy + 34, "+1", 28, C.violet, "s", "start"));
        d.fade(end, () => d.text(x + 18, hy - 14, "−1", 28, C.violet, "s", "start"));
        d.fade(zero, () => d.text(x + 18, H.base - 14, "0", 28, C.violet, "s", "start"));
      }
    });
    /* 48, 49: under the mark the subject answers one and the output model zero */
    const miss = s.on(48, "the subject model answers one", 0.5) * (1 - s.in(50, 0.5));
    if (miss > 0) {
      const [x, top] = O.at(th, 1);
      d.fade(miss, () => d.text(x - 16, top - 12, "1", 28, C.blue, "s", "end"));
      d.fade(miss * s.on(48, "the output model answers zero", 0.5), () => {
        d.dot(x, O.base, 9.5, C.bg);
        d.dot(x, O.base, 7, C.violet);
        d.text(x - 18, O.base - 12, "0", 28, C.violet, "s", "end");
      });
      d.fade(miss * s.on(49, "a miss of one", 0.5), () => {
        d.line(x + 16, top, x + 16, O.base, C.coral, 3.5);
        for (const y of [top, O.base]) d.line(x + 7, y, x + 25, y, C.coral, 3.5);
      });
      d.fade(miss * s.on(49, "a miss of one", 0.5), () => d.text(RIGHT, 170, "a miss of 1, the whole answer", 30, C.coral, "i"));
    }

    /* 54: any input, its activation, and its output */
    const ask = s.on(54, "turns the input into a number", 0.5) * (1 - s.in(55, 0.4));
    if (ask > 0) d.fade(ask, () => {
      const x = lerp(20, 200, ease(s.run(54, "turns the input into a number", "and the output is that number squared")));
      const act = hidden(th)(x), [px, hy] = H.at(x, act), [, oy] = O.at(x, act * act), shown = s.on(54, "and the output is that number squared", 0.4);
      d.fade(0.6, () => d.line(px, lerp(hy, O.base, shown), px, H.at(0, 1.1)[1], C.ink, 1.8, "3 7"));
      d.mark(px, hy, C.blue, 7);
      d.text(px + 16, hy - 12, V.signed(act), 27, C.blue, "s", "start");
      d.fade(shown, () => {
        d.mark(px, oy, C.blue, 7);
        d.text(px + 16, oy - 12, num(act * act), 27, C.blue, "s", "start");
      });
    });

    /* 56, 57: the same two probes, now reading the hidden curve */
    const re = s.on(56, "probe the same two inputs", 0.9);
    if (re > 0) {
      const act = s.on(56, "record the activations", 0.6);
      PROBES.forEach((p) => {
        V.probe(d, O, p, f(p), 0.55 * re);
        V.probe(d, H, p, hidden(th)(p), act);
      });
    }

    /* ---- the right column ---- */
    /* 40, 41: the fingerprint, two readings */
    const fp = s.on(40, "That's its fingerprint", 0.7) * (1 - s.on(42, "Inside, a hidden unit", 0.5));
    if (fp > 0) {
      V.bars(d, RIGHT, 480, outputs(th), fp, { h: 200, gap: 120, ghost: s.from(41) ? outputs(TH0) : null });
      d.fade(fp, () => {
        d.text(RIGHT - 60, 254, "probe 1", 25, C.gold, "i");
        d.text(RIGHT + 60, 254, "probe 2", 25, C.gold, "i");
        d.text(RIGHT, 578, "fingerprint", 32, C.gold, "i");
      });
    }
    /* 42, 43: what the output model computes, and its two perfect choices */
    const rule = s.on(42, "The output is the hidden value, squared", 0.6) * (1 - s.in(44, 0.5));
    d.fade(rule, () => d.text(RIGHT, 452, tint(C.violet, "output") + "  =  ( " + tint(C.violet, "hidden value") + " )" + sup("2"), 30, C.slate, "i"));
    d.fade(s.on(43, "Both choices give a perfect copy", 0.5) * (1 - s.in(44, 0.5)), () => {
      d.text(RIGHT - 18, 520, "two perfect choices", 28, C.pale, "i");
      d.check(RIGHT + 138, 510, C.ink, 11, 4);
    });
    /* 43 to 46: fingerprint, hypernetwork, weights */
    const hy = s.on(43, "the hypernetwork only has to pick one", 0.6) * (1 - s.in(47, 0.5));
    if (hy > 0) {
      V.bars(d, 1150, 300, outputs(th), hy, { h: 140, gap: 64, size: 25, ghost: s.from(44) ? outputs(TH0) : null });
      d.fade(hy, () => {
        d.text(1150, 132, "fingerprint", 27, C.gold, "i");
        d.arrow(1086, 230, 1036, 230, C.slate, 3);
        W.hyper(d, 974, 230, 0.85);
        d.text(974, 312, "hypernetwork", 26, C.green, "i");
        d.arrow(920, 230, 806, 230, C.slate, 3);
        d.text(863, 212, "weights", 26, C.violet, "i");
        d.fade(s.on(45, "Same fingerprint", 0.4), () => d.text(1150, 384, "the same", 26, C.gold, "i"));
      });
    }

    /* 47, 48: the hidden curve under the mark, through the slide */
    const plot = s.in(47, 0.6) * (1 - s.in(49, 0.5));
    if (plot > 0) d.fade(plot, () => {
      const at = (x, y) => [860 + 350 * x, 330 - 130 * y];
      d.line(860, 186, 860, 474, C.slate, 2.4);
      d.fade(0.7, () => d.line(860, 330, 1222, 330, C.slate, 2, "3 9"));
      [[1, "+1"], [0, "0"], [-1, "−1"]].forEach(([v, t]) => d.text(846, at(0, v)[1] + 9, t, 26, C.slate, "s", "end"));
      d.line(1210, 466, 1210, 482, C.slate, 2.4);
      d.text(1216, 520, "the slide, one hump", 27, C.slate, "i", "end");
      d.text(852, 150, "the hidden curve, under the mark", 26, C.violet, "i", "start");
      const others = s.on(47, "With no jump allowed", 0.9);
      [(x) => cos(PI * x ** 1.9), (x) => cos(PI * (1 - (1 - x) ** 2.4))].forEach((g) => d.fade(0.55, () => d.plot(g, 0, 1, at, C.slate, 2.4, "", others)));
      d.plot((x) => cos(PI * x * x * (2 - x)), 0, 1, at, C.violet, 5, "", s.from(48) ? 1 : replay);
      d.fade(s.on(47, "the hidden curve starts at plus one", 0.3), () => d.mark(...at(0, 1), C.violet, 8));
      d.fade(s.on(47, "reads minus one", 0.3), () => d.mark(...at(1, -1), C.violet, 8));
      d.fade(s.on(47, "it has to cross zero", 0.4), () => d.mark(...at(QS, 0), C.coral, 10));
    });
    /* 49: everything was in place except a continuous rule */
    [["Every wave has perfect weights", "perfect weights exist", 1], ["the fingerprint tells us", "the fingerprint is exact", 1], ["still no continuous rule", "one continuous rule", 0]]
      .forEach(([phrase, label, ok], i) => d.fade(s.on(49, phrase, 0.5) * (1 - s.in(50, 0.5)), () => {
        const y = 250 + i * 84;
        d.text(850, y + 10, label, 28, ok ? C.pale : C.ink, "i", "start");
        if (ok) d.check(1196, y, C.ink, 11, 4); else d.cross(1196, y, C.coral, 10, 4);
      }));

    /* 50 to 53: two squares, and how they share the curve */
    d.fade(s.on(50, "add up their two squares", 0.6) * out54, () =>
      d.text(RIGHT, 190, "( " + tint(C.violet, "hidden 1") + " )" + sup("2") + "  +  ( " + tint(C.rose, "hidden 2") + " )" + sup("2"), 30, C.ink, "i"));
    const share = s.on(51, "they share its height between them", 0.6) * out54;
    if (share > 0) d.fade(share, () => {
      const x0 = 850, w = 360, cut = x0 + w * a1 * a1;
      d.fill(x0, 330, Math.max(0, cut - x0), 30, C.violet, 3);
      d.fill(cut, 330, Math.max(0, x0 + w - cut), 30, C.rose, 3);
      d.text(x0, 408, "unit 1", 27, C.violet, "i", "start");
      d.text(x0 + w, 408, "unit 2", 27, C.rose, "i", "end");
      d.fade(s.on(51, "The first unit's share is the first probe reading", 0.5), () => {
        d.line(cut, 318, cut, 372, C.gold, 3);
        d.mark(cut, 312, C.gold, 7);
        d.text(RIGHT, 286, "first probe reading  " + num(a1 * a1), 27, C.gold, "i");
      });
    });
    d.fade(s.on(53, "always add up to exactly", 0.5) * out54, () => {
      d.text(RIGHT, 480, "=  the subject's curve", 30, C.blue, "i");
      d.fade(s.on(53, "the copy is perfect for every wave", 0.5), () => d.check(RIGHT, 546, C.green, 15, 5));
    });

    /* 54, 55: the hidden number, and what squaring does to it */
    const inside = s.on(54, "turns the input into a number", 0.5) * (1 - s.in(56, 0.5));
    d.fade(inside, () => {
      d.text(RIGHT, 210, tint(C.blue, "activation") + "  =  hidden unit ( input )", 30, C.slate, "i");
      d.fade(s.on(54, "and the output is that number squared", 0.5), () =>
        d.text(RIGHT, 270, tint(C.blue, "output") + "  =  ( " + tint(C.blue, "activation") + " )" + sup("2"), 30, C.slate, "i"));
      d.fade(flip, () => d.text(RIGHT, 400, "the hidden curve, upside down", 28, C.blue, "i"));
      d.fade(s.on(55, "they looked identical", 0.5), () => d.text(RIGHT, 452, "the same outputs", 28, C.pale, "i"));
    });

    /* 56, 57: two fingerprints from the same two probes */
    if (re > 0) {
      const act = s.on(56, "record the activations", 0.6), slid = s.from(57);
      V.bars(d, 912, 430, outputs(th), re, { h: 170, gap: 72, size: 25, ghost: slid ? outputs(TH0) : null });
      V.bars(d, 1136, 345, activations(th), act, { signed: true, h: 85, gap: 88, size: 25, format: V.signed, ghost: slid ? activations(TH0) : null });
      d.fade(re, () => d.text(912, 524, "outputs", 28, C.gold, "i"));
      d.fade(act, () => d.text(1136, 524, "activations", 28, C.gold, "i"));
      d.fade(act, () => d.text(RIGHT, 212, "the same two probes", 28, C.gold, "i"));
      d.fade(give * (1 - s.in(57, 0.4)), () => d.text(RIGHT, 590, "weights  =  ( h" + sub("1") + " ,  √2 h" + sub("2") + " − h" + sub("1") + " )", 28, C.pale, "i"));
      d.fade(clamp((again - 0.93) * 14), () => d.text(912, 566, "back at the start", 26, C.pale, "i"));
      d.fade(s.on(57, "Both readings have changed sign", 0.5), () => d.text(1136, 566, "both signs flipped", 26, C.pale, "i"));
    }
  });

  /* 58: the two fingerprints compared */
  const X = [800, 1070];
  d.fade(leave * (1 - s.in(60, 0.5)), () => {
    d.text(170, 196, "two fingerprints", 34, C.gold, "i", "start");
    V.bars(d, X[0], 214, outputs(TH0), 1, { h: 84, gap: 50, values: false });
    V.bars(d, X[1], 172, activations(TH0), 1, { signed: true, h: 42, gap: 50, values: false });
    d.text(X[0], 268, "outputs", 30, C.gold, "i");
    d.text(X[1], 268, "activations", 30, C.gold, "i");
    const rows = [["They use the same two probes", "the same two probes", 1], ["both settle every output", "settles every output", 1],
      ["But only one of them", "one hidden unit, written with no jump", 0]];
    rows.forEach(([phrase, label, first], i) => d.fade(s.on(58, phrase, 0.5), () => {
      const y = 372 + i * 82;
      d.fade(0.7, () => d.line(170, y - 46, 1160, y - 46, C.faint, 1.6));
      d.text(170, y + 10, label, 32, i === 2 ? C.ink : C.pale, "i", "start");
      if (first) d.check(X[0], y, C.ink); else d.cross(X[0], y, C.coral);
      d.check(X[1], y, i === 2 ? C.green : C.ink);
    }));
  });

  /* 60: the two questions the paper answers */
  d.fade(s.in(60, 0.5), () => {
    const both = s.on(60, "This paper is about both", 0.6);
    W.twoQuestions(d, s.on(60, "What does a fingerprint have to tell apart", 0.5), s.on(60, "And what does a continuous choice of weights have to remember", 0.5));
    d.fade(0.6 * s.on(60, "So there are two separate questions", 0.5) * (1 - both), () => d.line(640, 220, 640, 460, C.slate, 2, "3 9"));
    d.fade(0.6 * both, () => d.rect(96, 196, 1088, 296, C.slate, 2, 22));
  });
}

module.exports = { shots: [{ cues: [37], draw: bridge },
  { cues: [38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 60], draw: waveShot }] };
