/* One drawing function for the MP4 frames and the seekable transcript.
   Geometry uses a 1280 × 720 viewBox. Render every frame from its time,
   including after a seek, without relying on any previous frame. */
const film = (() => {
  "use strict";
  const { PI, sin, cos, abs, min, max, sqrt } = Math;
  const bg = "#0d151f",
    ink = "#f8f4e9",
    dim = "#b1c1cd",
    grid = "#354659";
  const gold = "#ffda74",
    orange = "#ffac75",
    blue = "#82c5ff",
    green = "#68dfbc",
    red = "#ff8882";
  const sans = "Lato,Arial,sans-serif",
    math = "DejaVu Sans,Arial,sans-serif";
  const serif = "Nimbus Roman,Georgia,serif";
  const clamp = (x) => min(1, max(0, x));
  function ease(x) {
    x = clamp(x);
    return x * x * (3 - 2 * x);
  }
  const mix = (a, b, t) => a + (b - a) * t;
  const num = (x) => (abs(x) < 0.005 ? 0 : x).toFixed(2).replace("-", "−");
  const escape = (s) => String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  const color = [gold, blue, green];
  const names = ["Observation", "Representation", "Selection"];
  let svg, chapter, k, t, p, m, figure;
  function line(x, y, X, Y, c = grid, w = 2, dash = "") {
    svg +=
      '<line x1="' +
      x +
      '" y1="' +
      y +
      '" x2="' +
      X +
      '" y2="' +
      Y +
      '" stroke="' +
      c +
      '" stroke-width="' +
      w +
      '" stroke-linecap="round" stroke-dasharray="' +
      (dash || "none") +
      '"/>';
  }
  function rect(x, y, w, h, c, r = 0, alpha = 1) {
    svg +=
      '<rect x="' +
      x +
      '" y="' +
      y +
      '" width="' +
      max(w, 0) +
      '" height="' +
      max(h, 0) +
      '" rx="' +
      r +
      '" fill="' +
      c +
      '" opacity="' +
      alpha +
      '"/>';
  }
  function dot(x, y, r, c, fill = c, w = 2) {
    svg +=
      '<circle cx="' +
      x +
      '" cy="' +
      y +
      '" r="' +
      r +
      '" fill="' +
      fill +
      '" stroke="' +
      c +
      '" stroke-width="' +
      w +
      '"/>';
  }
  function text(x, y, value, size = 28, c = ink, anchor = "start", weight = 400, font = sans) {
    svg +=
      '<text x="' +
      x +
      '" y="' +
      y +
      '" font-family="' +
      font +
      '" font-size="' +
      size +
      '" font-weight="' +
      weight +
      '" fill="' +
      c +
      '" text-anchor="' +
      anchor +
      '">' +
      escape(value) +
      "</text>";
  }
  function label(x, y, s, c = dim, anchor = "start") {
    text(x, y, s.toUpperCase(), 18, c, anchor, 700);
  }
  function eq(x, y, s, c = ink, size = 34, anchor = "start") {
    text(x, y, s, size, c, anchor, 400, math);
  }
  function title(s) {
    text(66, 145, s, 48, ink, "start", 400, serif);
  }
  function note(s, c = ink) {
    line(67, 602, 1213, 602);
    text(640, 657, s, 28, c, "middle", 700);
  }
  function group(alpha, fn) {
    svg += '<g opacity="' + clamp(alpha) + '">';
    fn();
    svg += "</g>";
  }
  function curve(fn, start, end, c = ink, w = 4, n = 80, fill = "none") {
    let path = "";
    for (let j = 0; j <= n; j++) {
      const [x, y] = fn(mix(start, end, j / n));
      path += (j === 0 ? "M" : "L") + x.toFixed(2) + " " + y.toFixed(2);
    }
    svg +=
      '<path d="' +
      path +
      '" stroke="' +
      c +
      '" stroke-linecap="round" stroke-linejoin="round" fill="' +
      fill +
      '" stroke-width="' +
      w +
      '"/>';
  }
  function arrow(x, y, X, Y, c = ink, w = 4) {
    const a = Math.atan2(Y - y, X - x),
      d = min(14, Math.hypot(Y - y, X - x) * 0.35);
    line(x, y, X, Y, c, w);
    for (const s of [-1, 1]) line(X, Y, X - d * cos(a + 0.52 * s), Y - d * sin(a + 0.52 * s), c, w);
  }
  function bar(x, y, width, v, c, thick = 12) {
    rect(x, y, width, thick, grid, thick / 2);
    rect(x, y, width * clamp(v), thick, c, thick / 2);
    dot(x + width * clamp(v), y + thick / 2, thick * 0.58, c);
  }
  function ring(x, y, r) {
    dot(x, y, r, grid, "none", 2.5);
    line(x - r - 17, y, x + r + 17, y, grid, 1.5);
    line(x, y - r - 17, x, y + r + 17, grid, 1.5);
  }
  function axis(x, y, r, a, c = gold) {
    line(x - r * cos(a), y + r * sin(a), x + r * cos(a), y - r * sin(a), c, 3, "7 7");
    dot(x - r * cos(a), y + r * sin(a), 5, c, bg);
    dot(x + r * cos(a), y - r * sin(a), 5, c, bg);
  }
  function unit(x, y, r, a, c = orange) {
    arrow(x, y, x + r * cos(a), y - r * sin(a), c, 5);
    dot(x, y, 4, c);
  }
  function column(x, y, name, value, c = ink, size = 32) {
    label(x, y, name, c);
    eq(x, y + 56, value, ink, size);
  }
  function chart(values, active = 3, left = 85, right = 740, top = 245) {
    for (let i = 0; i < 3; i++) {
      const y = top + 110 * i;
      group(i < active ? 1 : 0.28, () => {
        text(left, y, names[i], 29, color[i], "start", 700);
        if (i < active) eq(right, y, num(values[i]), ink, 30, "end");
        bar(left, y + 22, right - left, i < active ? values[i] : 0, color[i], 10);
      });
    }
  }
  function panel(focus) {
    const w = 1030,
      h = (w * 217) / 448,
      x = (1280 - w) / 2,
      y = 90;
    rect(x - 5, y - 5, w + 10, h + 10, "#ffffff", 7);
    svg +=
      '<image x="' +
      x +
      '" y="' +
      y +
      '" width="' +
      w +
      '" height="' +
      h +
      '" xlink:href="' +
      figure +
      '"/>';
    if (focus && (k !== 2 || p > 0.29)) {
      group(k === 2 ? ease((p - 0.29) / 0.14) : 1, () => {
        const a = focus === 1 ? x + 55 : x + 410,
          b = focus === 1 ? 336 : 608;
        rect(x, y, w, 265, bg, 0, 0.6);
        rect(focus === 1 ? a + b : x, y + 265, focus === 1 ? w - 391 : 410, h - 265, bg, 0, 0.6);
        rect(a, y + h - 8, b, 7, focus === 1 ? blue : orange, 3);
      });
    }
    note(
      focus === 1
        ? "One function. Choose weights for that function."
        : "One hypernetwork chooses weights across a family.",
      focus === 1 ? blue : orange,
    );
  }
  const introduction = typeof module === "undefined" ? drawIntro : require("./intro.js");
  const tools = {
    bg, ink, grid, dim, gold, orange, blue, green, red, serif,
    label, text, eq, title, note, column, line, rect, dot, curve, arrow, group, mix, ease, clamp, num,
    raw: markup => { svg += markup; },
  };

  function opening() {
    if (k <= 3) {
      const x = 950,
        y = 348,
        r = 175,
        a = (k - 1 + p) * PI * 0.75,
        b = PI / 5;
      label(72, 205, "The cost of continuous weight selection", gold);
      text(68, 307, ["","Change the","A small change","Suppose we know"][k], 62, ink, "start", 400, serif);
      text(68, 378, ["","output model","in the readings","every answer"][k], 62, ink, "start", 400, serif);
      text(73, 470, ["","Generate one vector instead.","The weights must stay close.","The observation error is zero."][k], 31, dim);
      ring(x, y, r);
      curve((q) => [x + r * cos(q), y - r * sin(q)], a - 1.2, a, dim, 3);
      axis(x, y, r, b);
      const z = r * cos(a - b),
        X = x + z * cos(b),
        Y = y - z * sin(b);
      line(x + r * cos(a), y - r * sin(a), X, Y, blue, 2.5, "5 6");
      dot(x + r * cos(a), y - r * sin(a), 7, blue);
      dot(X, Y, 7, orange);
      note(
        [
          "",
          "Does it matter how the output model represents the function?",
          "Nearby observations must lead to nearby weights.",
          "Can we know every answer and still fail to generate the weights?",
        ][k],
        k === 2 ? blue : ink,
      );
      return;
    }
    const a0 = 0.57;
    if (k <= 6) {
      title(
        [
          "",
          "",
          "",
          "",
          "A subject model with one weight vector",
          "Two arrows, one function",
          "The matrix remembers the line",
        ][k],
      );
      const x = 318,
        y = 370,
        r = 169,
        a = a0 + (k === 4 ? 0 : k === 5 ? PI * ease((p - 0.12) / 0.65) : PI);
      const b = k === 4 ? 1.5 - 0.48 * m : k === 5 ? 1.02 : 1.02 - 2 * PI * p;
      const d = cos(b - a),
        X = x + r * d * cos(a),
        Y = y - r * d * sin(a);
      ring(x, y, r);
      axis(x, y, r, a);
      unit(x, y, r, a);
      unit(x, y, r, b, blue);
      line(x + r * cos(b), y - r * sin(b), X, Y, dim, 2, "4 5");
      dot(X, Y, 6, gold);
      text(x + r * cos(b) * 1.14, y - r * sin(b) * 1.14 + 6, "x", 25, blue, "middle", 700);
      text(x, y + r + 42, "Unit inputs", 23, dim, "middle");
      column(
        638,
        243,
        k === 6 ? "Full observation" : "One square",
        k === 6 ? "P = uuᵀ" : "f(x) = (u · x)²",
        gold,
        42,
      );
      column(
        638,
        394,
        k === 6 ? "Every output" : "Same input, same output",
        k === 6 ? "xᵀPx = (u · x)²" : "(−u · x)² = (u · x)²",
        orange,
        34,
      );
      note(
        k === 4
          ? "Project onto the orange arrow, then square."
          : k === 5
            ? "Direction reverses. Squared response stays fixed."
            : "We know P exactly. Can we continuously choose a vector?",
        gold,
      );
      return;
    }
    if (k <= 12) {
      const x = 289,
        y = 367,
        r = 158;
      const progress =
        k === 7
          ? ease((p - 0.1) / 0.82)
          : k === 8
            ? 1
            : k === 9
              ? ease(p / 0.85)
              : 0.5 * ease(k === 10 ? p / 0.64 : 1);
      const a = PI * progress;
      title(
        k <= 8
          ? "A half turn returns the same reading"
          : k <= 10
            ? "Opposite signs force a zero"
            : "Test the output model at that zero",
      );
      ring(x, y, r);
      axis(x, y, r, a);
      curve((q) => [x + r * cos(q), y - r * sin(q)], 0, a, orange, 3);
      unit(x, y, r, a);
      text(x, 573, "Arrow  u", 23, orange, "middle", 700);
      if (k <= 8) {
        const X = 853;
        ring(X, y, r);
        axis(X, y, r, a);
        text(X, 573, "Observed line  P", 23, gold, "middle", 700);
        eq(568, 375, "→", dim, 42, "middle");
        note(
          k === 7
            ? "Follow u through 180 degrees."
            : "P returns to its starting value, so w(P) must return too.",
          gold,
        );
      } else if (k <= 10) {
        // An illustrative continuous choice w(P)=(1,0.7 P₁₂), returning at π.
        const f = (q) => cos(q) + 0.35 * sin(2 * q) * sin(q);
        const xy = (q) => [665 + q * 152, 366 - 119 * f(q)];
        arrow(x, y, x + 0.8 * r, y - 0.8 * r * 0.35 * sin(2 * a), blue, 4);
        label(903, 214, "One continuous example", dim, "middle");
        line(640, 366, 1170, 366, dim, 2);
        line(665, 236, 665, 494);
        curve(xy, 0, PI, grid, 4);
        curve(xy, 0, a, blue, 5);
        dot(...xy(a), 8, k === 10 ? red : blue);
        eq(641, 256, "+", dim, 25, "end");
        eq(642, 496, "−", dim, 25, "end");
        eq(903, 552, "w(P) · u", blue, 32, "middle");
        note(
          k === 9
            ? "Same weight at the ends. Opposite arrows."
            : "For every continuous choice, the dot product is zero somewhere.",
          k === 10 ? red : ink,
        );
      } else {
        column(614, 250, "Target at x = u", "(u · u)² = 1", orange, 42);
        column(614, 413, "Generated output", "(w(P) · u)² = 0", blue, 42);
        note(
          k === 11
            ? "Absolute error = 1"
            : "Returning zero everywhere already achieves worst-case error one.",
          red,
        );
      }
      return;
    }
    const spin = k === 13 ? 0.62 : k === 14 ? 0.62 + PI * 2 * ease(p) : 0.62;
    title(k === 15 ? "The observation never changed" : "Let the output model add two squares");
    const x = 305,
      y = 369,
      r = 164;
    ring(x, y, r);
    axis(x, y, r, spin);
    unit(x, y, r, spin);
    const vals = [cos(spin) ** 2, sin(spin) ** 2];
    const scale = k === 13 ? m : 1;
    for (let j = 0; j < 2; j++) {
      const Y = 233 + j * 115;
      label(600, Y, "Row " + (j + 1) + "  ·  squared response", blue);
      eq(1160, Y, num(vals[j]), ink, 30, "end");
      bar(600, Y + 23, 560, scale * vals[j], blue);
    }
    label(x, 573, "Test  x = u", orange, "middle");
    eq(600, 509, "‖Px‖² = xᵀPx", green, 39);
    eq(1160, 509, "1.00", green, 34, "end");
    note(
      k === 13
        ? "Use the two rows of P as weights."
        : k === 14
          ? "PᵀP = P, so the identity holds for every input."
          : "One square needs a sign choice. Two squares use P directly.",
      green,
    );
  }
  function errors() {
    if (k === 2 || k === 3) {
      panel(k - 1);
      return;
    }
    title(
      k === 1
        ? "What failed on the circle?"
        : k === 8
          ? "Count the squares in the output model"
          : "Three versions of the same task",
    );
    const active = k >= 5 ? min(3, k - 4) : 3;
    const details = [
      "Predict the desired behavior.",
      "Return one valid set of weights per reading.",
      "Choose those weights continuously.",
    ];
    for (let i = 0; i < 3; i++) {
      const y = 257 + 114 * i;
      group(k >= 5 && k < 8 && i >= active ? 0.21 : 1, () => {
        dot(97, y - 9, 23, color[i], "none", 2);
        text(97, y - 1, i + 1, 23, color[i], "middle", 700);
        text(149, y, names[i], 33, color[i], "start", 700);
        if (k < 8) text(505, y, details[i], 28, ink);
        else {
          eq(693, y, i === 2 ? "1" : "0", i === 2 ? red : green, 40, "middle");
          group(ease((p - 0.53) / 0.18), () => eq(1010, y, "0", green, 40, "middle"));
        }
      });
      if (i < 2) line(74, y + 51, 1199, y + 51);
    }
    if (k === 8) {
      label(693, 196, "One square", dim, "middle");
      label(1010, 196, "Two squares", dim, "middle");
    }
    note(
      k === 8
        ? "One more row changes only the cost of choosing weights continuously."
        : "Best worst-case error can only increase as requirements tighten.",
    );
  }
  // All coordinates in this triangle are barycentric. The same three
  // proportions set both the marker location and the plotted function.
  const V = [
    [108, 514],
    [570, 514],
    [339, 212],
  ];
  const blend = (pts, q) => pts[0].map((_, j) => q.reduce((a, v, i) => a + v * pts[i][j], 0));
  const pointOn = (a, b, f) => a.map((v, i) => mix(v, b[i], f));
  const seg = (a, b, c, w = 3, dash = "") => line(a[0], a[1], b[0], b[1], c, w, dash);
  function triangle(q) {
    for (let i = 0; i < 3; i++) {
      for (let j = 1; j <= 4; j++)
        seg(pointOn(V[i], V[(i + 1) % 3], j / 5), pointOn(V[i], V[(i + 2) % 3], j / 5), grid, 1);
      seg(V[i], V[(i + 1) % 3], dim, 2);
    }
    const xy = blend(V, q);
    V.forEach(([x, y], i) => {
      dot(x, y, 9, color[i]);
      eq(x, y + (i === 2 ? -22 : 48), ["A", "B", "C"][i], color[i], 28, "middle");
    });
    dot(...xy, 15, ink, bg, 3);
    dot(...xy, 6, ink);
  }
  function drawBlend(x, q) {
    triangle(q);
    label(683, 232, "Proportions at this reading", dim);
    for (let i = 0; i < 3; i++) {
      const y = 304 + i * 76;
      text(684, y, "ABC"[i], 30, color[i], "start", 700);
      rect(736, y - 21, 290, 19, grid, 6);
      if (q[i]) rect(736, y - 21, 290 * q[i], 19, color[i], 6);
      eq(1140, y, Math.round(100 * q[i]) + "%", color[i], 31, "end");
    }
    line(685, 528, 1140, 528, dim);
    dot(mix(685, 1140, (x - 77) / 1127), 528, 8, ink);
    note("The reading gives proportions. The mixture rule turns them into weights.");
  }
  function mixtures() {
    const a = [1, 0, 0],
      b = [0, 1, 0],
      c = [0, 0, 1],
      mid = [0.5, 0.5, 0],
      inside = [0.2, 0.3, 0.5];
    const travel = (frames, f = p) => {
      const s = clamp(f) * (frames.length - 1),
        j = min(frames.length - 2, Math.floor(s));
      return pointOn(frames[j], frames[j + 1], ease(s - j));
    };
    if (k <= 5 || k === 8 || k === 13 || k === 14 || k === 15) {
      const q =
        k === 1
          ? travel([a, mid, inside])
          : k === 2
            ? travel([inside, [0.5, 0.3, 0.2], inside])
            : k === 3
              ? travel([a, a, mid, mid, inside, inside])
              : k === 4
                ? inside
                : travel([inside, a, c, b, inside]);
      title(
        k === 1
          ? "When are the readings the only limit?"
          : k === 8
            ? "The converse is a mixture problem"
            : k === 13 || k === 14
              ? "What if mixtures cost us something?"
              : k === 15
                ? "One way to pass every mixture test"
                : "A whole family of requests in one triangle",
      );
      triangle(q);
      if (k === 13 || k === 14) {
        column(662, 246, "Free predictor", "Choose any blend", gold, 31);
        column(662, 374, "Continuous hypernetwork", "Return weights", green, 31);
        group(k === 14 ? ease(p * 4) : 0, () => eq(662, 549, "max penalty = μ(b)", ink, 36));
        note(
          k === 13
            ? "Fix the list of behaviors. Allow both rules to see the same reading."
            : "The mixture task itself attains the largest penalty for this list.",
          gold,
        );
        return;
      }
      if (k === 15) {
        q.forEach((v, i) => {
          const y = 247 + i * 125;
          rect(672, y - 37, 130, 72, "#192c3c", 11);
          eq(737, y + 10, ["A(x)", "B(x)", "C(x)"][i], color[i], 29, "middle");
          line(803, y, 1038, y, color[i], 2 + v * 4);
          eq(914, y - 15, Math.round(v * 100) + "%", color[i], 23, "middle");
          line(1038, y, 1093, 372, color[i], 2);
        });
        dot(1093, 372, 35, ink, bg);
        eq(1093, 383, "Σ", ink, 32, "middle");
        note("One fixed bank of networks. Generate just the final coefficients.");
        return;
      }
      const fs = [(x) => 0.85 * sin(PI * x), (x) => 0.74 * cos(1.46 * PI * x), (x) => 1.4 * x * x - 0.6];
      const coord = (x, h) => [914 + x * 241, 402 - h * 105];
      label(669, 227, "Proportions", dim);
      q.forEach((v, i) => {
        eq(675 + i * 181, 282, "ABC"[i] + " " + Math.round(v * 100) + "%", color[i], 25);
      });
      line(653, 402, 1175, 402, grid);
      fs.forEach((f, i) => group(0.42, () => curve((x) => coord(x, f(x)), -1, 1, color[i], 2.6)));
      curve(
        (x) =>
          coord(
            x,
            fs.reduce((s, f, i) => s + q[i] * f(x), 0),
          ),
        -1,
        1,
        ink,
        5,
      );
      text(915, 564, "Requested behavior", 24, ink, "middle");
      note(
        {
          1: "What would the output architecture have to guarantee?",
          2: "Each point specifies a different request.",
          3: "A corner, an edge and an interior point.",
          4: "Mix the answers at each input. Then look for weights.",
          5: "One continuous rule must work on the entire triangle.",
          8: "The proportions determine the target exactly.",
        }[k],
      );
      return;
    }
    if (k === 6 || k === 7) {
      title("A Meta Universal Approximation Theorem");
      label(90, 212, "Compact task space with continuous readings and targets", green);
      text(90, 268, "Can continuous weight generation match the infimum for free prediction?", 31, ink, "start", 700);
      if (k === 6) {
        group(ease((p - 0.28) * 3), () => {
          eq(640, 408, "selection  ≥  observation", blue, 44, "middle");
          text(640, 488, "When can we close the gap?", 32, ink, "middle");
        });
        note("Compare the best possible worst-case errors across all such problems.");
        return;
      }
      group(ease(p * 4), () => {
        eq(640, 354, "⇕", blue, 62, "middle");
        label(90, 430, "For every finite list and every positive tolerance", gold);
        text(90, 486, "One architecture approximates every blend with continuous weights.", 33, ink, "start", 700);
        eq(640, 558, "selection  =  observation", green, 32, "middle");
      });
      note("Neural hypernetworks must also approximate the continuous weight maps.");
      return;
    }
    if (k <= 12) {
      title(
        k < 11 ? "One answer can work for nearby readings" : k === 11 ? "Blend answers where the neighborhoods overlap" : "The blend is a point in the same triangle",
      );
      const y = 399,
        centers = [235, 620, 1005],
        wid = 275;
      const x =
        k === 9
          ? 235
          : k === 10
            ? 235 + 140 * ease(p)
            : k === 11
              ? mix(235, 805, ease(p))
              : mix(805, 1100, ease((p - .2) / .58));
      const weights = centers.map((z) => max(0, 1 - abs(x - z) / wid)),
        sum = weights.reduce((a, b) => a + b);
      // Preserve the three colors and project the moving reading into
      // the very same simplex that specified the original mixture test.
      if (k === 12) {
        drawBlend(x, weights.map(w => w / sum));
        return;
      }
      for (let i = 0; i < 3; i++) {
        const cx = centers[i],
          left = max(77, cx - wid),
          right = min(1204, cx + wid);
        const show =
          k === 9 ? 0 : k === 10 ? (i === 0 ? ease(p * 4) : 0) : k === 11 ? ease((p - i * 0.12) * 5) : 1;
        group(show, () => {
          curve((v) => [v, y - 123 * max(0, 1 - abs(v - cx) / wid)], left, right, color[i], 4);
          line(left, y + 25 + i * 18, right, y + 25 + i * 18, color[i], 6);
        });
        group(k < 11 && i !== 0 ? 0.12 : k === 11 && i > 0 ? show : 1, () => {
          text(cx, 229, "Answer " + "ABC"[i], 29, color[i], "middle", 700);
          if (k >= 11) eq(cx, 539, Math.round((100 * weights[i]) / sum) + "%", color[i], 32, "middle");
        });
      }
      line(77, y, 1204, y, dim);
      line(x, 242, x, 473, ink, 2, "4 6");
      dot(x, y, 8, ink);
      note(
        [
          "Choose answers with a little slack in the tolerance.",
          "The same choice stays good in an open neighborhood.",
          "Only the answers valid at this reading receive positive weight.",
          "Continuous proportions go in. Weights for the output model come out.",
        ][k - 9],
      );
      return;
    }
    title(k === 16 ? "Would testing every pair suffice?" : "A loop that a square root cannot close");
    const X = 324,
      Y = 383,
      R = 168,
      xx = 943;
    ring(X, Y, R);
    ring(xx, Y, R);
    const pts = [0, 1, 2].map((i) => [X + R * cos((2 * i * PI) / 3), Y - R * sin((2 * i * PI) / 3)]);
    pts.forEach((pt, i) => {
      seg(pt, pts[(i + 1) % 3], k === 16 && i > 0 ? grid : blue, 3);
      dot(...pt, 7, blue);
    });
    if (k === 16) {
      const z = pointOn(pts[0], pts[1], ease(p)),
        w = (z[0] - X) / R,
        v = (Y - z[1]) / R;
      dot(...z, 9, ink);
      unit(xx, Y, R * Math.sqrt(Math.hypot(w, v)), Math.atan2(v, w) / 2, gold);
      eq(637, 368, "z = w²", ink, 30, "middle");
    } else {
      const fraction = k === 17 ? ease(p) * 0.42 : 0.42 + 0.58 * ease(p / 0.77),
        arc = 2 * PI * fraction;
      curve((a) => [X + 0.5 * R * cos(a), Y - 0.5 * R * sin(a)], 0, arc, green, 4);
      curve((a) => [xx + 0.7071 * R * cos(a), Y - 0.7071 * R * sin(a)], 0, arc / 2, gold, 4);
      dot(X + 0.5 * R * cos(arc), Y - 0.5 * R * sin(arc), 9, green);
      dot(xx + 0.7071 * R, Y, 8, dim, bg);
      unit(xx, Y, R / sqrt(2), arc / 2, gold);
      eq(635, 365, "z = w²", ink, 31, "middle");
      if (k === 18) group(ease((p - 0.68) * 6), () => eq(635, 434, "μ = ½", green, 34, "middle"));
    }
    label(X, 579, "Desired value  z", blue, "middle");
    label(xx, 579, "One root  w", gold, "middle");
    note(
      k === 16
        ? "Every segment admits a continuous choice."
        : k === 17
          ? "Take the circle of radius ½ inside the triangle."
          : "An error below ½ would require a continuous choice all the way around.",
    );
  }
  // Each round asks about every possible continuation shorter than depth.
  // Only the answers from previous rounds may determine the next base.
  function prefixQueries(bits, depth) {
    if (!Number.isInteger(depth) || depth < 1) throw new RangeError("Expected a positive round depth");
    const rounds = [];
    for (let i = 0; i < bits.length; i += depth) {
      let level = [bits.slice(0, i)];
      const queries = [];
      for (let j = 0; j < min(depth, bits.length - i); j++) {
        queries.push(...level);
        level = level.flatMap(q => [q + "0", q + "1"]);
      }
      rounds.push(queries);
    }
    return rounds;
  }

  function probeTree() {
    const bits = "101101";
    const path = prefixQueries(bits, 1).flat();
    const panel = prefixQueries(bits, 6).flat();
    const pairs = prefixQueries(bits, 2);
    if (k === 18) {
      title("How many answers? How many rounds?");
      label(98, 227, "Schedule", dim);
      label(711, 227, "Prefix answers", gold, "middle");
      label(1059, 227, "Rounds", blue, "middle");
      const rows = [
        ["Follow each answer", path.length, path.length],
        ["Plan the entire panel", panel.length, 1],
        ["Plan two bits at a time", pairs.flat().length, pairs.length],
      ];
      rows.forEach(([name, answers, rounds], i) => {
        const y = 298 + i * 112;
        text(98, y, name, 32, ink, "start", 700);
        eq(711, y, answers, gold, 39, "middle");
        group(ease((p - 0.16) * 5), () => {
          eq(1059, y, rounds, blue, 39, "middle");
          for (let j = 0; j < rounds; j++) {
            const x = 1059 + 26 * (j - (rounds - 1) / 2);
            dot(x, y + 24, 7, blue, j < 6 * p ? blue : bg);
          }
        });
        if (i < 2) line(90, y + 55, 1190, y + 55);
      });
      note("A pass can score many known prefixes. A new answer can change the next batch.");
      return;
    }
    const fixed = k === 16 && p >= 0.46;
    title(k === 15 ? "One next bit for every prefix"
      : k === 17 ? "Two bits in each round"
      : fixed ? "What if we plan every probe in advance?" : "Follow a single path");
    const xy = q => [65 + 768 * ((parseInt(q || "0", 2) + 0.5) / 2 ** q.length), 222 + 62 * q.length];
    const visible = q => k === 15 ? ease((p - q.length * 0.105) * 7) : 1;
    const round = q => pairs.findIndex(batch => batch.includes(q));
    const selected = q => {
      if (k === 15) return 0;
      if (k === 17) return round(q) < 0 ? 0 : ease((p - round(q) * 0.29) * 6);
      return path.includes(q) ? ease((p - q.length * 0.064) * 10)
        : ease((p - 0.46 - 0.063 * q.length) * 8);
    };
    const tint = q => k === 17 ? color[round(q)] : path.includes(q) ? blue : gold;
    // Six levels store answers to prefixes of length 0 through 5. The
    // sixth answer is a bit in the table, never a seventh query below it.
    for (const q of panel.slice(1)) {
      const a = xy(q.slice(0, -1)), b = xy(q);
      group(visible(q), () => seg(a, b, grid, 2));
      if (path.includes(q) || (k === 17 && round(q) >= 0))
        group(selected(q), () => seg(a, b, tint(q), 4));
    }
    for (const q of panel) {
      const point = xy(q);
      group(visible(q), () => dot(...point, 6, dim, bg));
      if (selected(q)) group(selected(q), () => dot(...point, 8, bg, tint(q)));
    }
    for (const bit of ["0", "1"]) {
      const [x, y] = pointOn(xy(""), xy(bit), 0.55);
      group(visible(bit), () => eq(x, y - 12, bit, dim, 21, "middle"));
    }
    line(860, 186, 860, 564);
    label(953, 193, "Prefix", dim, "middle");
    label(1136, 193, "Next bit", dim, "middle");
    path.forEach((q, i) => {
      const y = xy(q)[1] + 9;
      group(visible(q), () => {
        const c = k === 17 ? color[Math.floor(i / 2)] : blue;
        eq(953, y, q || "∅", dim, 24, "middle");
        arrow(1024, y - 9, 1069, y - 9, grid, 2.5);
        group(k === 15 ? ease((p - 0.21 - i * 0.112) * 10) : selected(q), () =>
          eq(1136, y, bits[i], c, 28, "middle"));
      });
    });
    if (k === 17) {
      pairs.forEach((batch, i) => group(selected(batch[0]), () => {
        const x = 190 + 254 * i;
        text(x, 574, "Round " + (i + 1) + " · " + batch.length + " probes", 22, color[i], "middle", 700);
      }));
    } else {
      text(449, 574, k === 15 ? "A dot represents one possible question."
        : fixed ? "1 + 2 + 4 + 8 + 16 + 32 = 63" : "Each answer selects the next prefix.", 24, dim, "middle");
    }
    note(k === 15 ? "Start with the empty prefix. Find the next six bits."
      : k === 17 ? "Probe the current prefix and both children. Three rounds cost 9 probes."
      : fixed ? "Any omitted prefix could be on the path. The worst case takes 63 probes."
      : "Ask only at the six prefixes on the path.", k === 17 || fixed ? gold : blue);
  }

  function streaming() {
    if (k === 19) {
      title("One block at a time for a fixed panel");
      label(116, 213, "Probes", blue, "middle");
      label(1148, 213, "Answers", green, "middle");
      const progress = 3 * ease((p - 0.06) / 0.86);
      const active = min(2, Math.floor(progress));
      const step = progress - active;
      const centers = [316, 632, 948];
      centers.forEach((x, i) => {
        const loaded = i === active && step < 0.94;
        label(x, 213, "Block " + (i + 1), loaded ? gold : dim, "middle");
        rect(x - 80, 237, 160, 260, loaded ? gold : grid, 12, loaded ? 0.16 : 0.26);
        if (loaded) rect(x - 80, 237, 160, 5, gold, 2);
        text(x, 543, loaded ? "In memory" : i < progress ? "Released" : "Waiting", 23,
          loaded ? gold : dim, "middle", 700);
      });
      const stops = [116, 474, 790, 1148];
      const cursor = mix(stops[active], stops[active + 1], ease((step - 0.1) / 0.79));
      for (let i = 0; i < 4; i++) {
        const y = 278 + 59 * i;
        line(116, y, 1148, y, grid, 2);
        line(116, y, cursor, y, blue, 3);
        dot(116, y, 7, blue);
        dot(1148, y, 7, green, bg);
        dot(cursor, y, 9, bg, progress === 3 ? green : gold);
      }
      note("Keep the activations. Release each block after the last probe passes.");
      return;
    }
    if (k === 20) {
      title("Add one weighted output at a time");
      const values = [2, 4, 6], shares = [0.2, 0.3, 0.5];
      label(95, 216, "At one input", dim);
      label(472, 216, "Share × output", dim, "middle");
      label(1002, 216, "Running sum", green, "middle");
      let total = 0;
      shares.forEach((share, i) => {
        const y = 291 + 110 * i, term = share * values[i];
        const a = ease((p - 0.04 - 0.27 * i) / 0.2);
        total += term;
        group(0.26 + 0.74 * a, () => {
          eq(93, y, "ABC"[i] + "(x) = " + values[i], color[i], 30);
          eq(472, y, num(share) + " × " + values[i] + " = " + num(term), ink, 28, "middle");
        });
        arrow(661, y - 10, 820, y - 10, grid, 3);
        group(a, () => {
          dot(mix(661, 820, a), y - 10, 7, color[i]);
          eq(1002, y, num(total - term) + " + " + num(term) + " = " + num(total), green, 28, "middle");
        });
        if (i < 2) line(90, y + 47, 1190, y + 47);
      });
      note("If the terms are accessible separately, add each weighted output and release it.");
      return;
    }

    const trade = k === 22;
    title(trade ? "What still has to fit in memory?" : "Regenerate each block on the way back");
    const forward = trade ? 3 : 3 * ease(p / 0.42);
    const reverse = trade ? 0 : 3 * ease((p - 0.45) / 0.43);
    const recompute = trade ? ease((p - 0.58) / 0.25) : 0;
    const x = i => 115 + 350 * i;
    const y = 316;
    for (let i = 0; i < 3; i++) {
      const cx = x(i) + 175;
      const replay = reverse > 0 && reverse < 3 && 2 - Math.floor(reverse) === i;
      const live = replay || (forward < 3 && Math.floor(forward) === i) || (i === 0 && recompute > 0);
      const c = live ? gold : dim;
      rect(cx - 78, y - 37, 156, 74, live ? "#493e28" : "#1c2b3b", 9);
      text(cx, y + 9, "Block " + (i + 1), 26, c, "middle", 700);
      arrow(x(i) + 37, y, cx - 88, y, c, 2.5);
      arrow(cx + 88, y, x(i + 1) - 37, y, c, 2.5);
      if (!trade) {
        const a = ease(reverse - (2 - i));
        group(a, () => arrow(x(i + 1) - 27, 417, x(i) + 27, 417, green, 3));
        if (replay) {
          label(cx, 391, "Replay weights", gold, "middle");
          dot(mix(x(i + 1) - 27, x(i) + 27, a), 417, 7, green);
        }
      }
    }
    for (let i = 0; i <= 3; i++) {
      const skip = trade && i === 1 && recompute > 0;
      const c = skip ? orange : i === 3 ? green : blue;
      group(i ? 0.2 + 0.8 * ease(forward - i + 1) : 1, () => {
        dot(x(i), y, 31, c, bg, 2.5);
        eq(x(i), y + 9, "h" + "₀₁₂₃"[i], c, 26, "middle");
        label(x(i), 247, i === 3 ? "Output" : skip ? "Recompute" : "Save", c, "middle");
      });
    }
    if (trade) {
      if (recompute > 0 && recompute < 1)
        dot(mix(x(0) + 32, x(1) - 32, recompute), y + 57, 7, orange);
      line(85, 405, 1195, 405);
      ["Training state", "Saved activations", "Largest local step"].forEach((s, i) => {
        const cx = 240 + 400 * i;
        text(cx, 478, s, 28, color[i], "middle", 700);
        text(cx, 526, ["Parameters and optimizer", "Inputs kept for replay", "One block and its gradient"][i],
          22, dim, "middle");
      });
      note("To recover h₁, run the first block again from h₀.", orange);
    } else {
      text(640, 489, reverse > 0 ? "Backward pass · replay from each saved input"
        : "Forward pass · save the input to each block", 29, reverse > 0 ? green : blue, "middle", 700);
      text(640, 548, "Same inputs, parameters, operations and random choices", 25, dim, "middle");
      note("Deterministic replay gives the same gradient as keeping every block.", green);
    }
  }

  function sizing() {
    if (k >= 15) return k <= 18 ? probeTree() : streaming();
    if (k <= 7) {
      title(
        k === 1
          ? "Two budgets, one accuracy goal"
          : k < 4
            ? "All task information passes through the code"
            : "Three limits. The largest one decides.",
      );
      const blocks = [
        ["Subject", "u"],
        ["Readings", "Au"],
        ["Code", "H(Au)"],
        ["Output", "R(H(Au))"],
      ];
      blocks.forEach(([s, v], i) => {
        const x = 74 + i * 295,
          cc = [ink, gold, blue, green][i];
        label(x + 111, 219, s, cc, "middle");
        rect(x, 239, 222, 76, "#1c2b3b", 10);
        eq(x + 111, 288, v, cc, 29, "middle");
        if (i < 3) arrow(x + 233, 277, x + 281, 277, dim, 3);
      });
      if (k <= 3) {
        column(116, 417, "Target", "Bu", gold, 40);
        column(460, 417, "Input constraint", "‖u‖ ≤ 1", blue, 40);
        column(857, 417, "Allowed outputs", "V", green, 40);
        note(
          [
            "How many readings? How many generated coordinates?",
            "Worst Euclidean distance over the entire unit ball.",
            "The output map gets the code and no other task information.",
          ][k - 1],
        );
        return;
      }
      const labs = ["Unseen by probes", "Outside output span", "Beyond code size"];
      const vals = ["‖B on ker A‖", "‖(I − Π)B‖", "σᵣ₊₁(B)"];
      for (let i = 0; i < 3; i++) {
        const x = 232 + i * 404;
        group(i <= k - 4 ? 1 : 0.15, () => {
          label(x, 418, labs[i], color[i], "middle");
          eq(x, 493, vals[i], ink, 34, "middle");
          line(x - 121, 530, x + 121, 530, color[i], 4);
        });
      }
      note(
        [
          "Opposite unseen inputs produce the same readings.",
          "Some targets extend beyond what any output can express.",
          "A continuous code of size r must lose at least the next singular value.",
          "Theorem 2    ·    A linear rule attains the largest of the three bounds.",
        ][k - 4],
        k === 7 ? gold : ink,
      );
      return;
    }
    if (k <= 10) {
      title("How many probes for a single sum?");
      const n =
        k === 8
          ? 0
          : k === 9
            ? Math.round(99 * ease((p - 0.32) / 0.58))
            : p < .29 || p >= .65 ? 99 : 98;
      for (let i = 0; i < 100; i++) {
        const x = 117 + (i % 10) * 36,
          y = 204 + Math.floor(i / 10) * 36;
        rect(x, y, 27, 27, k === 8 ? blue : i < n ? green : grid, 5);
      }
      label(607, 221, "Target", gold);
      eq(607, 287, "(u₁ + ⋯ + u₁₀₀) / 10", ink, 38);
      label(607, 369, k === 8 ? "One direct measurement" : n + " observed coordinates", green);
      eq(607, 437, k === 8 ? "Error = 0" : "√(1 − " + n + " / 100)", ink, 40);
      if (k !== 8) eq(607, 521, (n === 99 || n === 0 ? "= " : "≈ ") + num(sqrt(1 - n / 100)), n === 99 ? green : orange, 40);
      note(
        k === 8
          ? "The output needs one number."
          : k === 9
            ? "Measuring an individual coordinate reveals just one term."
            : "A tolerance of 0.1 requires 99 coordinate probes.",
        k === 10 ? green : ink,
      );
      return;
    }
    title(
      k === 11
        ? "Can one number encode a triangle?"
        : k === 12
          ? "Two different blends, one answer"
          : "The cost of one missing coordinate",
    );
    const corners = [
        [112, 514],
        [697, 514],
        [310, 233],
      ],
      foot = [310, 514],
      mid = [310, 373.5];
    const height = k === 11 ? 0 : k === 12 ? ease(p / 0.54) : 1;
    const collapse = k === 13 ? ease((p - 0.4) / 0.5) : k === 14 ? 1 : 0;
    for (let i = 0; i < 3; i++) {
      seg(corners[i], corners[(i + 1) % 3], dim, 2);
      dot(...corners[i], 8, color[i]);
      eq(corners[i][0], corners[i][1] + (i === 2 ? -20 : 44), "ABC"[i], color[i], 25, "middle");
    }
    if (k === 11) {
      const q = [0.4 + 0.25 * sin(p * PI * 2), 0.29],
        xy = blend(corners, [...q, 1 - q[0] - q[1]]);
      dot(...xy, 10, ink);
      arrow(743, 373, 864, 373, dim);
      line(913, 373, 1150, 373, blue, 5);
      dot(913 + 237 * q[0], 373, 9, ink);
      label(1030, 304, "One coordinate", blue, "middle");
    } else {
      seg(corners[2], pointOn(corners[2], foot, height), gold, 4, "7 6");
      group(height, () => {
        dot(...foot, 9, gold);
        line(foot[0] + 7, foot[1] - 18, foot[0] + 19, foot[1] - 18, dim);
        line(foot[0] + 19, foot[1] - 18, foot[0] + 19, foot[1] - 6, dim);
        column(798, 263, "One vertex", "C", green, 34);
        column(798, 392, "Opposite edge", "A and B", gold, 34);
      });
      group(collapse, () => {
        line(112, mid[1], 697, mid[1], blue, 4);
        for (const pt of [...corners, foot]) {
          const end = pointOn(pt, [pt[0], mid[1]], collapse);
          seg(pt, end, blue, 2, "4 5");
          dot(...end, 8, ink);
        }
        label(525, 354, "Halfway", blue, "middle");
      });
    }
    note(
      [
        "Known mixture proportions. One continuous coordinate. A freely chosen readout.",
        "Some vertex and some point on the opposite edge must have the same code.",
        "Minimum worst error = half the shortest altitude.",
        "Corollary 3    ·    m items, m − 2 coordinates, identifiable proportions.",
      ][k - 11],
    );
  }
  function squares() {
    const a = PI / 3,
      x = 337,
      y = 380,
      r = 166;
    if (k === 13) {
      title("A finite list approaches the half-turn");
      const n = [3, 4, 6, 10, 18, 36][Math.min(5, Math.floor(p * 6))];
      ring(x, y, r);
      for (let i = 0; i < n; i++) {
        const angle = ((i - (n - 1) / 2) * PI) / n;
        axis(x, y, r, angle, grid);
        unit(x, y, r, angle, gold);
      }
      column(700, 254, "Equally spaced lines", "m = " + n, gold, 37);
      label(700, 415, "Worst list of length m", green);
      eq(700, 485, "cos²(π / 2m)  ≈  " + (cos(PI / (2 * n)) ** 2).toFixed(3), ink, 37);
      note("Corollary 4    ·    Every finite list costs less than one. The limit is one.");
      return;
    }
    if (k === 2) {
      title("One square for a blend of three squares");
      const q = [0.35 + 0.24 * cos(2 * PI * p), 0.29 + 0.12 * sin(2 * PI * p)];
      q.push(1 - q[0] - q[1]);
      triangle(q);
      label(668, 244, "Requested behavior", gold);
      q.forEach((v, i) =>
        eq(
          675,
          296 + i * 51,
          (i === 0 ? "   " : "+ ") + v.toFixed(2) + " × " + "ABC"[i] + "(x)",
          color[i],
          31,
        ),
      );
      column(675, 491, "Output model", "(w · x)²", ink, 37);
      note("The proportions are known exactly. The output gets a single weight vector.");
      return;
    }
    title(
      [
        "",
        "Three lines, three squared projections",
        "",
        "Which way should the arrow point?",
        "Choose the short angle for one pair",
        "The gap is a variance",
        "Can all three pairs take the short angle?",
        "One pair has to take the long angle",
        "Choose the closest set of arrow tips",
        "One distance gives the exact error",
        "What costs us the three quarters?",
        "The center forces a representation error",
        "The cost of a shared choice",
      ][k],
    );
    const angles = [0, a, -a];
    let flip = 1;
    if (k === 7 && p > 0.37 && p < 0.79) flip = -1;
    const dirs = [0, flip === 1 ? a : a + PI, -a];
    const xy = (a, t = 1) => [x + r * cos(a) * t, y - r * sin(a) * t];
    ring(x, y, r);
    if (k === 11) {
      dot(x, y, r / 2, blue, "none", 3);
      const ang = (p - 0.5) * PI * 0.75;
      unit(x, y, r, ang, green);
      unit(x, y, r, ang + PI / 2, gold);
      label(x, 577, "Gold input perpendicular to the weight", gold, "middle");
      column(690, 263, "Desired on every unit input", "½", blue, 46);
      column(690, 415, "Output on the gold input", "0", gold, 46);
      note("The equal blend is the matrix I / 2. One square always misses a direction.");
      return;
    }
    for (let i = 0; i < 3; i++) {
      if ((k === 4 || k === 5) && i === 2) continue;
      group(k === 1 ? ease((p - i * 0.21) * 6) : 1, () => axis(x, y, r, angles[i], color[i]));
      if (k > 1)
        group(k === 6 && i !== 0 ? ease((p - i * 0.21) * 5) : 1, () => {
          const angle = k === 3 && p > 0.48 && i === 1 ? a + PI : dirs[i];
          unit(x, y, r, angle, color[i]);
          eq(...xy(angle, 1.19), "ABC"[i], color[i], 23, "middle");
        });
    }
    if (k === 1 || k === 3) {
      column(
        672,
        256,
        k === 1 ? "Subject models" : "Two choices per line",
        k === 1 ? "f(x) = (u · x)²" : "u   or   −u",
        gold,
        39,
      );
      column(
        672,
        423,
        k === 1 ? "Angles" : "Same behavior",
        k === 1 ? "0°    60°    120°" : "(−u · x)² = (u · x)²",
        blue,
        34,
      );
      note(
        k === 1
          ? "Each function by itself needs just one square."
          : "Either direction works at the corner. A shared edge must respect that choice.",
      );
      return;
    }
    if (k === 4 || k === 5) {
      const s = k === 4 ? ease(p) : 0.5;
      seg(xy(0), xy(a), ink, 3, "4 5");
      const w = pointOn(xy(0), xy(a), s);
      arrow(x, y, ...w, ink, 4);
      dot(...w, 7, ink);
      column(690, 245, "Angle between arrows", "60°", blue, 40);
      column(
        690,
        411,
        k === 4 ? "Generated weight" : "Maximum variance",
        k === 4 ? "(1 − t) u  +  t v" : "¼ × 1²  =  ¼",
        green,
        35,
      );
      note(
        k === 4
          ? "Move from one direction to the other along the chord."
          : "The two arrow tips are one unit apart. The worst blend is halfway.",
      );
      return;
    }
    if (k >= 7) {
      const from = xy(flip === 1 ? a : 0),
        to = xy(flip === 1 ? -a : a + PI);
      seg(from, to, red, 4, "6 5");
      if (k === 9) {
        const v = pointOn(from, to, ease((p - 0.59) / 0.40)),
          h = [x, v[1]];
        line(x, y - r, x, y + r, dim, 2, "5 5");
        seg([x, y], v, ink, 3);
        seg(v, h, dim, 2, "4 4");
        dot(...v, 8, ink);
        dot(...h, 7, gold);
        eq(x - 18, y + 9, "0", gold, 24, "end");
      }
    }
    if (k <= 9) {
      column(
        699,
        247,
        k === 6 ? "A to B and A to C" : "Farthest pair",
        k === 6 ? "60°    and    60°" : k === 7 ? "120°" : "Distance  √3",
        gold,
        37,
      );
      column(
        699,
        411,
        k === 6 ? "B to C" : k === 7 ? "Angle after one flip" : "Optimal uniform error",
        k < 8 ? "120°" : "¼ × (√3)²  =  ¾",
        red,
        35,
      );
      note(
        k === 6
          ? "A single choice must agree at each shared corner."
          : k === 7
            ? "The long edge changes places. It never disappears."
            : k === 8
              ? "Choose the signs that minimize the longest chord."
              : "On the chord direction, the target stays at ¾ while the response crosses zero.",
      );
      return;
    }
    chart([0, 0.5, 0.75], k === 10 ? 1 : 3, 657, 1182, 242);
    note(
      k === 10
        ? "The proportions identify the desired behavior without error."
        : "The same three lines separate all three limits.",
      k === 12 ? gold : ink,
    );
  }

  function factors() {
    if (k <= 5) {
      const cap = k >= 4,
        gain = cap ? mix(0.5, 1, m) : 0.5;
      title(cap ? "A ceiling on the output model" : "An exact line and an uncertain gain");
      column(83, 242, "Target on unit inputs", "a xᵀPx", orange, 46);
      column(573, 242, "What we observe", "P   and   t", gold, 42);
      eq(1188, 295, "|t − a| ≤ 0.1", ink, 31, "end");
      const loc = (v) => 126 + 1000 * v,
        Y = 451;
      line(loc(0), Y, loc(1), Y, grid, 5);
      for (let j = 0; j <= 10; j++) {
        const x = loc(j / 10);
        line(x, Y - 7, x, Y + 7, dim, 1.5);
        if (j % 2 === 0 || j === 5) eq(x, Y + 53, (j / 10).toFixed(1), dim, 22, "middle");
      }
      if (cap) {
        const stop = 0.6,
          z = min(stop, gain);
        line(loc(stop), Y - 65, loc(stop), Y + 14, blue, 3);
        label(loc(stop), Y - 81, "Cap", blue, "middle");
        if (gain > stop) line(loc(stop), Y, loc(gain), Y, red, 7);
        dot(loc(gain), Y, 9, orange);
        dot(loc(z), Y, 8, blue);
        if (m === 1) eq(loc(0.8), Y - 20, "0.40", red, 26, "middle");
      } else {
        const w = k === 1 ? 0.1 * ease((p - 0.48) * 3) : 0.1;
        line(loc(0.5 - w), Y, loc(0.5 + w), Y, gold, 7);
        for (const v of [0.5 - w, 0.5 + w]) dot(loc(v), Y, 8, gold);
        dot(loc(0.5), Y, 9, ink, bg, 3);
        label(loc(0.5), Y - 42, "Reading", gold, "middle");
      }
      note(
        [
          "",
          "The gain and the reading both lie between zero and one.",
          "Two possible gains, one observation.",
          "Guessing the reading achieves the smallest worst-case error, 0.10.",
          "The target can reach one. The output model stops at 0.60.",
          "Choose either sign for each line. One square attains error 0.40.",
        ][k],
        cap ? blue : gold,
      );
      return;
    }
    if (k <= 8) {
      title(k === 6 ? "From one square to a sum of squares" : "All r responses must vanish together");
      const x = 220,
        y = 375,
        r = 123,
        a = k === 6 ? 0.63 : PI * ease((p - 0.15) / 0.58);
      ring(x, y, r);
      axis(x, y, r, a);
      unit(x, y, r, a);
      label(x, 551, "Unit input", orange, "middle");
      for (let i = 0; i < 3; i++) {
        const Y = 255 + i * 115;
        line(369, y, 506, Y, grid, 2);
        line(616, Y, 779, y, grid, 2);
        rect(505, Y - 29, 113, 58, blue, 11, 0.13);
        eq(562, Y + 10, ["h₁ · u", "…", "hᵣ · u"][i], blue, 26, "middle");
      }
      dot(814, y, 40, green, bg);
      eq(814, y + 11, "Σ", green, 35, "middle");
      column(903, 285, k === 6 ? "No bias" : "Odd map", k === 6 ? "‖Hx‖²" : "H(uuᵀ)u", blue, 38);
      if (k === 7) eq(903, 425, "F(−u) = −F(u)", orange, 29);
      if (k === 8) {
        eq(903, 425, "r < n", orange, 34);
        eq(903, 488, "F(u) = 0", red, 33);
      }
      note(
        k === 6
          ? "Each of r rows acts on n input coordinates. Square each response, then add."
          : k === 7
            ? "The matrix is unchanged. Every row response flips sign."
            : "Borsuk–Ulam on the unit sphere  ·  Test at full gain, x = u",
        k === 8 ? red : ink,
      );
      return;
    }
    if (k <= 11) {
      title(
        k === 9
          ? "Which constraint is costing us?"
          : k === 10
            ? "Give the output model n rows"
            : "Now lift the output cap",
      );
      const v =
        k === 9
          ? 1
          : k === 10
            ? mix(1, 0.4, ease((p - 0.1) / 0.5))
            : mix(0.4, 0.1, ease((p - 0.54) / 0.32));
      const b = k === 11 ? 1 - v : 0.6;
      chart([0.1, k === 11 ? v : 0.4, v], 3, 88, 670, 241);
      label(798, 229, "Theorem 4    /    three sharp errors", gold);
      eq(798, 302, k === 9 ? "r < n" : "r ≥ n", blue, 38);
      eq(798, 371, "b = " + num(b), ink, 33);
      eq(798, 433, "η = 0.10", ink, 33);
      eq(798, 516, k === 9 ? "H = 0  suffices" : "H = √g(t)  P", k === 9 ? red : green, 30);
      note(
        k === 9
          ? "Widening the hypernetwork alone cannot lower the last error."
          : k === 10
            ? "Scale P by the square root of the clipped estimate g(t)."
            : "At width n and cap 0.90, only the observation error remains.",
        k === 9 ? red : green,
      );
      return;
    }
    if (k <= 13) {
      title("Same functions, different weight coordinates");
      label(90, 235, "Return a factor", blue);
      label(705, 235, "Return the matrix", green);
      eq(90, 312, "‖Hx‖²", ink, 44);
      eq(705, 312, "xᵀMx", ink, 44);
      eq(90, 387, "HᵀH = M", dim, 32);
      eq(705, 387, "M = g(t) P", dim, 32);
      line(608, 217, 608, 542);
      text(90, 474, "Best continuous error  ·  r < n", 23, dim);
      label(705, 474, "Same rank and output limits", dim);
      eq(90, 539, "1.00", red, 45);
      eq(705, 539, num(mix(1, 0.4, k === 12 ? m : 1)), green, 45);
      note("With cap 0.60 and uncertainty 0.10, direct matrix output avoids the sign choice.");
      return;
    }
    title("Generating a low-rank update");
    const pts = [132, 445, 817, 1137],
      Y = 341;
    for (let i = 0; i < 3; i++) arrow(pts[i] + 72, Y, pts[i + 1] - 76, Y, grid, 4);
    for (let i = 0; i < 4; i++) {
      const x = pts[i];
      const count = i === 1 || i === 2 ? 2 : 5;
      for (let j = 0; j < count; j++)
        dot(x, Y + 42 * (j - (count - 1) / 2), 10, i === 0 ? orange : i === 3 ? green : blue);
      eq(x, 538, ["x", "Vx", "Vx", "UVx"][i], ink, 28, "middle");
    }
    label(295, 285, "Compress", blue, "middle");
    text(635, 285, "r coordinates", 22, blue, "middle", 700);
    label(983, 285, "Expand", blue, "middle");
    const travel = 3 * ease(p);
    const i = min(2, Math.floor(travel));
    dot(mix(pts[i] + 72, pts[i + 1] - 76, travel - i), Y, 7, gold);
    note(
      k === 14
        ? "Corollary 5   ·   Target aPx, both factors generated from (P, t)."
        : "The guarantee concerns all projection tasks and all unit inputs.",
    );
  }
  function band(x, y, r, tau) {
    // Orthographic view with u₁ as the vertical coordinate.
    dot(x, y, r, grid, "none", 2);
    for (const f of [-0.8, -0.55, -0.3, 0, 0.3, 0.55, 0.8])
      curve((q) => [x + r * f * sin(q), y - r * cos(q)], 0, PI, grid, 1.7);
    for (const z of [-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75]) {
      const w = r * sqrt(1 - z * z);
      line(x - w, y + r * z, x + w, y + r * z, grid, 1.7);
    }
    if (!tau) return;
    const h = r * tau;
    for (let i = 0; i < 36; i++) {
      const v = (i + 0.5) / 36,
        z = h * v,
        w = sqrt(r * r - z * z);
      for (const sign of [-1, 1])
        rect(x - w, y + sign * z - h / 72, 2 * w, h / 36 + 0.5, red, 0, 0.18 + 0.65 * (1 - v * v));
    }
    line(x - r, y, x + r, y, red, 2.5);
    dot(x, y - r, 4, dim);
    dot(x, y + r, 4, dim);
  }
  function means() {
    if (k === 7) {
      title("How many tests give a 95% chance of a hit?");
      band(284, 370, 168, .01);
      label(284, 576, "One percent of directions", gold, "middle");
      const n = Math.round(mix(100,299,ease((p-.35)/.43)));
      const hit = 1 - .99 ** n;
      label(594, 237, "Independent uniform directions", dim);
      eq(594, 311, "N = " + n, ink, 40);
      eq(594, 383, "1 − 0.99ᴺ ≈ " + (100*hit).toFixed(2) + "%", ink, 35);
      rect(594, 433, 520, 23, grid, 5);
      rect(594, 433, 520*hit, 23, hit>=.95 ? green : blue, 5);
      line(1088,420,1088,475,gold,3);
      text(1088,511,"95%",27,gold,"middle");
      note(n===299 ? "298 tests give 94.996%. The 299th takes us over 95%." :
        "A hit means any positive error for this fixed rule.");
      return;
    }
    if (k > 7) k--;
    if (k <= 7) {
      title(
        k <= 2
          ? "What would a test run see?"
          : k <= 5
            ? "A shrinking band of failures"
            : k === 6
              ? "A hundred perfect tests?"
              : "Test one direction on the equator",
      );
      const tau = k <= 3 ? 0.32 : k === 4 ? mix(0.32, 0.01, ease((p - 0.17) / 0.65)) : 0.01;
      band(284, 370, 168, k <= 2 ? 0 : tau);
      if (k <= 2) {
        const z = 0.88 * sin(PI * (p * 2 + (k === 2 ? 0.23 : 0)));
        dot(284 + 99 * cos(2 * PI * p), 370 - 168 * z, 9, orange);
        column(594, 237, "Uniform random direction", "n = 3,    r = 1", gold, 39);
        column(594, 399, "Exact measurement", "a = t = b = 1", green, 39);
        note("First maximize error over inputs. Then average over tasks.");
      } else if (k <= 5) {
        const X = 650,
          Y = 495,
          W = 485,
          H = 205;
        label(X, 222, "Worst input error", red);
        eq(1144, 224, "τ = " + num(tau), gold, 29, "end");
        line(X, Y - H - 18, X, Y, dim);
        line(X, Y, X + W, Y, dim);
        const xy = (z) => [X + z * W, Y - H * (1 - (z / tau) ** 2)];
        curve(xy, 0, tau, red, 4);
        dot(X, Y - H, 6, red);
        line(X + tau * W, Y, X + W, Y, green, 4);
        eq(X - 18, Y - H + 5, "1", dim, 22, "end");
        eq(X - 18, Y + 5, "0", dim, 22, "end");
        eq(X + W, Y + 37, "1", dim, 22, "middle");
        eq(X + W * 0.48, Y + 48, "s = |u₁|", ink, 27, "middle");
        label(284, 576, "Uniform sphere", dim, "middle");
        note(
          k === 3
            ? "Divide the first row of P by the larger of its length and τ."
            : k === 4
              ? "The peak stays at one as the mean falls to 2τ / 3."
              : "The first coordinate falls in the band with probability 0.01.",
          k === 5 ? gold : ink,
        );
      } else {
        const count = k === 6 ? Math.round(100 * ease(p / 0.6)) : 100;
        if (k === 7) dot(317, 370, 10, red, ink, 4);
        for (let i = 0; i < 100; i++)
          dot(597 + 26 * (i % 10), 251 + 26 * Math.floor(i / 10), 6, i < count ? green : grid);
        label(713, 536, "Independent tasks", dim, "middle");
        label(917, 300, k === 6 ? "All miss the band" : "On the equator", dim);
        eq(917, 372, k === 6 ? "0.99¹⁰⁰" : "u₁ = 0", ink, 40);
        eq(917, 452, k === 6 ? "≈ 37%" : "Error 1", k === 6 ? gold : red, 46);
        note(
          k === 6
            ? "A perfect score on a random test set can miss every failure."
            : "This deliberate test uses the geometry of this particular hypernetwork.",
        );
      }
      return;
    }
    title("How fast can the mean error fall?");
    label(86, 229, "Hypernetwork sensitivity", blue);
    eq(86, 295, "Lip(H) ≤ L", ink, 38);
    eq(86, 387, "1 ≤ r < n", dim, 31);
    eq(86, 456, "L ≥ 4", dim, 31);
    label(86, 537, "Operator norm on both matrices", dim);
    if (k === 9) {
      const X = 918,
        Y = 365,
        R = 155;
      ring(X, Y, R);
      const a = 0.48,
        h = 0.24 * (1 - 0.45 * m);
      curve((q) => [X + R * cos(q), Y - R * sin(q)], a - h, a + h, red, 11);
      dot(X + R * cos(a), Y - R * sin(a), 8, ink, red, 3);
      eq(X, 362, "Loss ≥ ¾", red, 30, "middle");
      text(X, 402, "near the zero", 24, dim, "middle");
      note("Every great r-sphere contains a zero and a patch of large error.");
    } else {
      label(652, 229, "Best mean of worst-input errors", green);
      eq(652, 309, "order  1 / Lʳ", green, 43);
      label(652, 409, "Best worst-case error", red);
      eq(652, 485, "1", red, 47);
      note(
        k === 8
          ? "Limit how quickly the returned matrix changes."
          : "Theorem 5    ·    Fixed n and r as L grows. The constants can depend on dimension.",
      );
    }
  }

  function recovery() {
    if (k <= 2) {
      title("How far apart must the predictions be?");
      const x = (a) => 204 + 872 * a,
        y = 375,
        d = k === 2 ? 0.1 * ease(p * 2) : 0;
      line(x(0), y, x(1), y, grid, 3);
      for (const a of [0, 1]) {
        const c = a === 0 ? gold : orange;
        rect(x(a - d), y - 23, 1744 * d, 46, c, 6, 0.18);
        line(x(a - d), y, x(a + d), y, c, 5);
        dot(x(a), y, 9, c);
        eq(x(a), y - 67, "Target " + a, c, 29, "middle");
      }
      if (d > 0) {
        line(x(d), y + 80, x(1 - d), y + 80, blue, 3);
        for (const a of [d, 1 - d]) {
          line(x(a), y + 23, x(a), y + 90, blue, 2);
          eq(x(a), y + 131, num(a), dim, 25, "middle");
        }
        eq(640, y + 134, num(1 - 2 * d), blue, 38, "middle");
      }
      note(
        k === 1
          ? "Two tasks. Two desired outputs."
          : "With tolerance 0.10, the prediction must still move by 0.80.",
      );
      return;
    }
    if (k <= 8) {
      const adding = k >= 7,
        noise = k < 5 ? 0 : k === 5 ? 0.005 * ease(p * 2) : 0.005;
      const center = adding ? (k === 7 ? mix(0.01, 0.11, ease(p * 2)) : 0.11) : 0.01;
      const gap = max(0, center - 2 * noise);
      const scale = adding ? 530 / 0.11 : 320 / 0.01,
        X = 406,
        Y = 375;
      const left = X - (center * scale) / 2,
        right = X + (center * scale) / 2,
        width = noise * scale;
      title(
        k === 4
          ? "What does the slope measure?"
          : k === 5 || k === 6
            ? "Allow noise in either direction"
            : adding
              ? "A second probe restores separation"
              : "A very steep prediction",
      );
      for (const [x, c, txt] of [
        [left, gold, "Task A"],
        [right, orange, "Task B"],
      ]) {
        text(X + (x < X ? -1 : 1) * max(91, abs(x - X)), Y - 74, txt, 28, c, "middle", 700);
        rect(x - width, Y - 29, 2 * width, 58, c, 7, 0.2);
        line(x - width, Y, x + width, Y, c, 4);
        dot(x, Y, 8, c);
      }
      if (gap < 0.00001) {
        dot(X, Y, 10, red, ink, 4);
        eq(X, Y + 91, "Same reading", red, 28, "middle");
      } else {
        line(left + width, Y + 58, right - width, Y + 58, green, 3);
        for (const x of [left + width, right - width]) line(x, Y + 44, x, Y + 72, green, 3);
        if (!((k === 5 || k === 7) && p < 0.5)) eq(X, Y + 107, "gap = " + num(gap), green, 27, "middle");
      }
      label(
        X,
        546,
        adding ? "Second probe  ·  distance 0.11" : "First probe  ·  distance 0.01",
        dim,
        "middle",
      );
      label(813, 239, "Tolerance   0.10", dim);
      eq(813, 311, "η = " + noise.toFixed(3), gold, 30);
      if ((k === 5 || k === 7) && p < 0.5) {
        label(813, 408, k === 5 ? "Expand both intervals" : "Separate the readings", gold);
      } else if (k === 4) {
        label(813, 408, "Realized behavior", blue);
        eq(813, 467, "A = R ∘ H", ink, 36);
      } else if (gap < 0.00001) {
        label(813, 408, "Best error", red);
        eq(813, 478, "0.50", red, 54);
      } else {
        label(813, 408, "Least slope", blue);
        eq(813, 465, "0.80 / " + num(gap), ink, 31);
        if ((k !== 7 && k !== 5) || (m === 1 && p >= 0.5))
          eq(813, 537, "= " + Math.round(0.8 / gap), blue, 40);
      }
      note(
        k === 4
          ? "Bound the slope of the behavior as a function of the readings."
          : k === 5 || k === 6
            ? "One admissible reading now has two incompatible targets."
            : adding
              ? "The noise is unchanged. The new panel allows a slope of eight."
              : "At a gap of 0.01, a slope of at least 80 is necessary.",
        k === 5 || k === 6 ? red : ink,
      );
      return;
    }
    if (k === 9) {
      title("Can three distances span the gap?");
      const parts = [
        [0, .1, gold, "ε", "0.10"],
        [.1, .9, blue, "L g", "8 × 0.10"],
        [.9, 1, orange, "ε", "0.10"],
      ];
      const X = a => 204 + 872 * a;
      line(X(0), 375, X(1), 375, grid, 4);
      parts.forEach(([a,b,c,s,v], i) => {
        const f = ease((p - [.12,.36,.60][i])/.15);
        group(f, () => {
          line(X(a),375,X(mix(a,b,f)),375,c,7);
          for (const x of [a,b]) dot(X(x),375,8,c);
          eq(X((a+b)/2),312,s,c,36,"middle");
          eq(X((a+b)/2),451,v,c,30,"middle");
        });
      });
      group(ease((p-.77)*6),()=>eq(640,546,"Δ  ≤  ε  +  L g  +  ε",ink,39,"middle"));
      note("The same unit gap. Two allowed errors and one change in prediction.");
      return;
    }
    title("A test before training");
    eq(640, 266, "Δ  ≤  2ε  +  Lg", ink, 56, "middle");
    const labels = [
      ["Δ", "Target distance", orange],
      ["2ε", "Two error budgets", gold],
      ["L", "Allowed slope", blue],
      ["g", "Closest reading gap", green],
    ];
    labels.forEach(([v, desc, c], i) => {
      const x = 181 + 306 * i;
      group(ease((t - 0.4 * i) / 0.65), () => {
        eq(x, 405, v, c, 40, "middle");
        text(x, 460, desc, 25, dim, "middle");
      });
    });
    text(640, 553, "Check every pair using the largest absolute coordinate difference.", 26, dim, "middle");
    note(
      k === 11
        ? "Passing covers free prediction on these cases. Check the output model separately."
        : "Proposition 1    ·    g = max(0, measured distance − twice the noise bound)",
    );
  }
  // The three hinges have fixed knots at 0, 1 and 2. Positive rescaling
  // changes their parameters while preserving the entire subject curve.
  function fingerprintModel(a, b, scale, edit, tail, recover) {
    const factors = [scale, 1 / scale, scale];
    const raw = [a, b - 2 * a, a - 2 * b + tail].map((v, i) => {
      const r = factors[i];
      return [r, -i * r, v / r];
    });
    const F = x => raw.reduce((y, [r, bias, v]) => y + v * max(0, r * x + bias), 0);
    const A = F(1), B = F(2), C = recover * F(3);
    const D = mix(B, B > 0.55 ? 0.2 : 0.9, edit);
    const W = [A, D - 2 * A, A - 2 * D + C];
    const G = x => W.reduce((y, v, i) => y + v * max(0, x - i), 0);
    return { raw, F, A, B, C, D, W, G };
  }

  function fingerprint() {
    const phase = (cue, start, duration) => ease((k - cue + p - start) / duration);
    const scale = 1 + phase(14, 0.12, 0.57);
    const edit = phase(15, 0.06, 0.4) - phase(16, 0, 0.22);
    const tail = 0.7 * phase(16, 0.24, 0.38);
    const recover = phase(17, 0.29, 0.39);
    const { raw, F, A, B, C, D, W, G } = fingerprintModel(0.8, 0.3, scale, edit, tail, recover);
    const vec = values => "(" + values.map(num).join(", ") + ")";
    const headings = [
      "Nine parameters in a subject model",
      "Two readings locate one point",
      "A plane of output weights",
      "Different weights, the same function",
      "Edit the second coordinate",
      "What do the two probes miss?",
      "A third reading lifts the weights off the plane",
      "Why did two readings work?",
    ];
    text(66, 114, headings[k - 11], 43, ink, "start", 400, serif);
    const readA = phase(12, 0.05, 0.16), readB = phase(12, 0.26, 0.18);
    const third = phase(17, 0.02, 0.17), generated = phase(13, 0.09, 0.28);
    line(470, 149, 470, 398);
    line(781, 149, 781, 398);
    label(263, 163, "Subject model", blue, "middle");
    label(625, 163, "Fingerprint", blue, "middle");
    label(1000, 163, "Generated weights", gold, "middle");

    // Put the incoming and outgoing coefficients on their own edges.
    // The signed number inside each ReLU is the bias.
    const weight = n => num(n).replace(/\.?0+$/, "");
    raw.forEach(([r, bias, v], i) => {
      const y = 277 + (i - 1) * 69;
      line(89, 277, 199, y, blue, 1.5 + r);
      line(327, y, 437, 277, blue, 1.5 + abs(v), v < 0 ? "6 5" : "");
      rect(199, y - 21, 128, 42, "#1c2b3b", 8);
      text(263, y + 7, "ReLU(· " + (bias ? "− " : "+ ") + weight(abs(bias)) + ")", 19, ink, "middle");
      if (k === 11) {
        const pulse = ease((p - 0.1 * i) * 2.3);
        const point = pulse < 0.5
          ? pointOn([89, 277], [199, y], pulse * 2)
          : pointOn([327, y], [437, 277], 2 * pulse - 1);
        if (pulse > 0 && pulse < 1) dot(...point, 5, gold);
      }
      const baseline = i === 0 ? 214 : i === 1 ? 284 : 353;
      for (const [x, value] of [[146, r], [380, v]]) {
        if (i === 1) rect(x - 29, baseline - 19, 58, 25, bg, 3);
        text(x, baseline, weight(value), 21, ink, "middle", 700);
      }
    });
    for (const [x, symbol] of [[89, "x"], [437, "Σ"]]) {
      dot(x, 277, 21, blue, bg, 2.5);
      eq(x, 285, symbol, ink, 24, "middle");
    }
    text(263, 400, "Input weight   ·   Bias   ·   Output weight", 20, dim, "middle");

    const Z = (a, b) => [548 + 154 * a, 349 - 154 * b];
    // Project in the basis v₁, v₂, v₃. Keep the unit square and its
    // image fixed as the copy, edit and recovery move through them.
    const P = (a, b, c = 0) => [1000 + 157 * (a - b), 351 - 53 * a - 68 * b - 125 * c];
    const corners = [P(0, 0), P(1, 0), P(1, 1), P(0, 1), P(0, 0)];
    group(0.14, () => curve(i => corners[i], 0, 4, gold, 1, 4, gold));
    for (let i = 0; i <= 5; i++) {
      const q = i / 5;
      seg(Z(q, 0), Z(q, 1), i ? grid : dim, 1.5);
      seg(Z(0, q), Z(1, q), i ? grid : dim, 1.5);
      seg(P(q, 0), P(q, 1), i % 5 ? grid : gold, 1.5);
      seg(P(0, q), P(1, q), i % 5 ? grid : gold, 1.5);
    }
    text(532, 356, "0", 18, dim, "end");
    text(532, 202, "1", 18, dim, "end");
    text(702, 371, "1", 18, dim, "middle");
    text(625, 371, "f(1)", 19, ink, "middle");
    text(517, 277, "f(2)", 19, ink, "middle");
    text(824, 287, "b", 22, gold, "middle");
    text(1176, 304, "a", 22, gold, "middle");
    text(1000, 373, "0", 18, dim, "middle");
    group(readA, () => seg(Z(A, 0), Z(A, B), blue, 2.5, "4 4"));
    group(readB, () => {
      seg(Z(0, B), Z(A, B), blue, 2.5, "4 4");
      dot(...Z(A, B), 8, bg, blue);
      eq(625, 401, vec(third ? [A, B, F(3)] : [A, B]), blue, 22, "middle");
    });
    if (edit > 0) {
      seg(Z(A, B), Z(A, D), gold, 2.5, "5 4");
      dot(...Z(A, D), 7, bg, gold);
    }
    group(generated, () => {
      const a = A * phase(13, 0.16, 0.32), b = D * phase(13, 0.48, 0.3);
      seg(P(0, b), P(a, b), gold, 2.5, "5 4");
      seg(P(a, 0), P(a, b), gold, 2.5, "5 4");
      if (edit > 0) {
        dot(...P(A, B), 6, bg, blue);
        seg(P(A, B), P(A, D), blue, 2.5, "4 4");
      }
      if (C > 0) {
        dot(...P(A, D), 6, gold, bg);
        seg(P(A, D), P(A, D, C), gold, 3, "5 5");
        group(recover, () => text(P(A, D)[0] + 18, P(A, D, C)[1] + 6, "c", 23, gold));
      }
      dot(...P(a, b, C), 9, bg, gold);
      group(phase(13, 0.72, 0.14), () => eq(1000, 401, vec(W), gold, 23, "middle"));
    });

    line(67, 417, 1213, 417);
    const X = x => 124 + 242 * x, Y = y => 561 - 112 * y;
    for (const h of [0, 0.5, 1]) {
      line(X(0), Y(h), X(3), Y(h), grid, 1.5);
      text(106, Y(h) + 6, h, 18, dim, "end");
    }
    for (const x of [0, 1, 2, 3]) {
      line(X(x), Y(0), X(x), Y(1), grid, 1.5);
      text(X(x), 587, x, 19, dim, "middle");
      if (x) {
        line(X(x - 1), Y(F(x - 1)), X(x), Y(F(x)), blue, 6);
        group(phase(13, 0.74, 0.16), () =>
          line(X(x - 1), Y(G(x - 1)), X(x), Y(G(x)), gold, 3.5, "11 9"));
      }
    }
    text(876, 587, "x", 20, dim);
    for (const [x, opacity] of [[1, readA], [2, readB], [3, third]]) {
      group(opacity, () => {
        line(X(x), Y(F(x)), X(x), Y(0), dim, 1.5, "3 5");
        dot(X(x), Y(F(x)), 7, bg, blue);
        const baseline = Y(F(x)) + (x === 2 ? 26 : -16);
        rect(X(x) - 50, baseline - 17, 100, 21, bg, 2);
        text(X(x), baseline, "f(" + x + ") = " + num(F(x)), 20, ink, "middle", 700);
      });
    }
    if (edit > 0) {
      dot(X(2), Y(D), 7, bg, gold);
      group(edit, () => {
        rect(X(2) - 50, Y(D) - 31, 100, 22, bg, 2);
        text(X(2), Y(D) - 13, "g(2) = " + num(D), 20, gold, "middle", 700);
      });
    }
    if (tail > 0 && !third) {
      line(X(3), Y(F(3)), X(3), Y(0), orange, 2.5, "4 4");
      rect(X(3) - 50, Y(F(3)) - 31, 100, 22, bg, 2);
      text(X(3), Y(F(3)) - 13, "Δ = " + num(tail), 21, orange, "middle", 700);
    }
    line(931, 462, 993, 462, blue, 5);
    text(1011, 470, "Subject model", 24, blue, "start", 700);
    group(phase(13, 0.74, 0.16), () => {
      line(931, 505, 993, 505, gold, 4, "10 8");
      text(1011, 513, "Output model", 24, gold, "start", 700);
      const gap = max(...[0, 1, 2, 3].map(x => abs(F(x) - G(x))));
      text(931, 565, (edit ? "Largest edit   " : "Max error   ") + num(gap), 25, gap > 0.005 ? orange : green);
    });

    if (k === 11) note("Each unit adds a bias before the ReLU. Sum the three weighted outputs.");
    else if (k === 12) note("Plot a = f(1) horizontally and b = f(2) vertically.", blue);
    else if (k === 14) note("Scale the units by 2, ½ and 2. Divide the output weights by the same factors.");
    else if (k === 15) note("Keep a = 0.80 and set b to 0.90. The curves still agree on [0, 1].", gold);
    else if (k === 16) note("Add 0.70 ReLU(x − 2) to the subject. Both readings stay fixed.", orange);
    else {
      line(67, 602, 1213, 602);
      eq(640, 639, k === 13
        ? "W = a v₁ + b v₂  v₁ = (1, −2, 1)  v₂ = (0, 1, −2)"
        : "W = a v₁ + b v₂ + c v₃  c = f(3) = 0.70  v₃ = (0, 0, 1)", gold, 25, "middle");
      text(640, 680, k === 18
        ? "These directions were chosen by hand. A learned decoder must find them."
        : "Fixed output features     ReLU(x)     ·     ReLU(x − 1)     ·     ReLU(x − 2)", 24, ink, "middle", 700);
    }
  }

  // Both modalities use the same ordered pair of probes. The scores are illustrative.
  function sharedCoordinates() {
    const compare = k === 20;
    const phase = (start, length) => ease((p - start) / length);
    const rows = [
      { model: "Text model", input: "Written input", scores: [0.9, 0.1], tint: blue },
      { model: "Audio model", input: "Spoken input", scores: [0.8, 0.2], tint: gold },
    ];
    text(66, 114, compare ? "A shared behavioral weight space" : "One word, two kinds of input",
      43, ink, "start", 400, serif);
    const waveform = (x, y, width, height, progress) => {
      // A schematic onset, sustained vowel and fade, independent of playback history.
      for (let j = 0; j < 53; j++) {
        const u = j / 52;
        const envelope = 0.06 + 0.38 * Math.exp(-850 * (u - 0.12) ** 2)
          + 0.88 * Math.exp(-14 * (u - 0.53) ** 2);
        const h = height * envelope * (0.48 + 0.52 * abs(sin(21 * u + 0.4 * cos(39 * u))));
        const X = x + width * u;
        line(X, y - h, X, y + h, u <= progress ? gold : grid, width / 84);
      }
    };
    line(66, 366, compare ? 698 : 1213, 366);
    if (!compare) {
      text(640, 173, "How strongly does each model predict the label “blue”?", 28, ink, "middle", 700);
      rows.forEach(({ model, input, tint }, i) => {
        const y = 277 + i * 198;
        const reveal = phase(i ? 0.28 : 0.55, 0.22);
        text(76, y + 8, input, 26, dim);
        rect(282, y - 60, 320, 120, "#1c2b3b", 12);
        if (i) {
          waveform(310, y - 15, 264, 33, reveal);
          text(442, y + 41, "“blue”", 22, gold, "middle");
        } else {
          text(442, y + 15, "blue", 55, blue, "middle", 400, serif);
        }
        arrow(628, y, 755, y, grid, 3);
        group(reveal, () => arrow(628, y, 755, y, tint, 3));
        rect(787, y - 50, 351, 100, "#1c2b3b", 12);
        text(962, y + 10, model, 32, tint, "middle", 700);
      });
      note("Keep the word fixed. Change how it reaches the model.");
      return;
    }

    // x and y refer to the prompts, never to the two modalities.
    text(74, 178, "Illustrative scores", 25, ink, "start", 700);
    text(74, 215, "Label “blue”", 23, dim);
    text(394, 215, "x · “blue”", 23, dim, "middle");
    text(597, 215, "y · “red”", 23, dim, "middle");
    line(66, 231, 698, 231);
    const X = u => 816 + 340 * u, Y = v => 532 - 340 * v;
    text(986, 166, "y · Score for “blue” on “red”", 23, ink, "middle", 700);
    text(986, 581, "x · Score for “blue” on “blue”", 23, ink, "middle", 700);
    for (let j = 0; j <= 5; j++) {
      const u = j / 5;
      line(X(u), Y(0), X(u), Y(1), j ? grid : dim, 1.5);
      line(X(0), Y(u), X(1), Y(u), j ? grid : dim, 1.5);
      text(800, Y(u) + 6, u, 18, dim, "end");
      text(X(u), 554, u, 18, dim, "middle");
    }
    rows.forEach(({ model, scores: [a, b], tint }, i) => {
      const y = 287 + 139 * i, appear = phase(0.04 + i * 0.19, 0.13);
      text(74, y, model, 27, tint, "start", 700);
      if (i) waveform(76, y + 34, 152, 21, 1);
      else text(74, y + 38, "Written words", 22, dim);
      group(appear, () => {
        eq(394, y + 18, num(a), tint, 32, "middle");
        eq(597, y + 18, num(b), tint, 32, "middle");
        const travel = phase(0.33 + 0.24 * i, 0.24);
        const x = mix(675, X(a), travel), v = mix(y + 8, Y(b), travel);
        group(phase(0.54 + 0.24 * i, 0.1), () => {
          line(X(0), Y(b), X(a), Y(b), tint, 1.8, "4 6");
          line(X(a), Y(0), X(a), Y(b), tint, 1.8, "4 6");
          text(1069, Y(b) - 9, i ? "Audio" : "Text", 19, tint, "end", 700);
        });
        dot(x, v, 9, bg, tint, 2.5);
      });
      group(appear, () => eq(209 + i * 330, 561, "(" + num(a) + ", " + num(b) + ")", tint, 26, "middle"));
    });
    note("Both models score the same label on matched prompts. Their scores can differ.");
  }

  function affine() {
    if (k >= 19) return sharedCoordinates();
    if (k >= 11) return fingerprint();
    if (k <= 4) {
      title(
        k === 1 ? "Freeze the features. Generate the last layer." : "Blend good choices where they overlap",
      );
      if (k === 1) {
        const x = 548,
          y = 372;
        for (let i = 0; i < 4; i++) {
          const Y = y + (i - 1.5) * 83;
          line(228, y, x - 37, Y, grid);
          line(x + 37, Y, 1000, y, blue, 2.5);
          dot(x, Y, 31, blue, bg);
          eq(x, Y + 8, ["b₁", "b₂", "…", "bₘ"][i], ink, 26, "middle");
          const a = ease((p * 1.6 - 0.1 * i) * 1.3);
          dot(mix(x + 37, 1000, a), mix(Y, y, a), 5, gold);
        }
        dot(228, y, 40, ink, bg);
        eq(228, y + 11, "x", ink, 32, "middle");
        dot(1000, y, 40, green, bg);
        eq(1000, y + 11, "Σ", green, 34, "middle");
        label(x, 574, "Fixed features", blue, "middle");
        label(1000, 574, "Linear readout", green, "middle");
        note("An affine output model with convex weights has no continuous selection penalty.");
        return;
      }
      for (let j = 0; j < 2; j++) {
        const x = 503 + 278 * j,
          c = j ? green : blue;
        const y = 360;
        const len = j ? [-45, 575] : [-575, 45];
        group(0.12, () => dot(x, y, 180, c, c));
        dot(x, y, 180, c, "none", 2);
        text(x + len[j] * 0.26, 370, j ? "B" : "A", 35, c, "middle", 700);
      }
      const u = k === 2 ? 0.5 : k === 3 ? 0.5 : ease((p - 0.1) / 0.73);
      const v = k === 4 ? ease((u - 0.42) / 0.16) : k === 3 ? 0.5 : ease((p - 0.12) / 0.72);
      const X = k < 4 ? 642 : 416 + 452 * u;
      line(X, 285, X, 433, ink, 2, "5 7");
      dot(X, 359, 8, ink);
      eq(640, 578, num(1 - v) + " A  +  " + num(v) + " B", ink, 29, "middle");
      note(
        k === 2
          ? "Convexity keeps every blend inside the error tolerance."
          : k === 3
            ? "The circles mark readings where A or B works with slack."
            : "Proposition 2    ·    The two infima agree. Exact minimizers need not vary continuously.",
      );
      return;
    }
    if (k === 5) {
      title("Why averaging factors can fail");
      const x = 640,
        y = 371,
        r = 166;
      column(87,289,"Mix the answers","(1 + 1) / 2",green,34);
      column(934,289,"Mix the arrows","(u − u) / 2",red,34);
      eq(87,463,"Output  1",green,32);
      group(ease((p-.49)*6),()=>eq(934,463,"Output  0",red,32));
      ring(x, y, r);
      for (const sign of [-1, 1]) {
        unit(x, y, r, sign === 1 ? 0 : PI, blue);
        eq(x + sign * (r + 57), y + 9, sign === 1 ? "u" : "−u", blue, 32, "middle");
      }
      dot(x + r * (1 - ease(p / 0.62)), y, 10, red);
      group(ease((p - 0.48) * 5), () => text(x, y + 91, "Zero vector", 27, red, "middle", 700));
      note("At input u both arrows give one. Their midpoint gives zero.", red);
      return;
    }
    if (k === 10) {
      title("Can finitely many probes suffice?");
      label(90,218,"All available probes",gold);
      text(90,274,"Every pair needing different answers can be told apart.",34,ink);
      arrow(120,320,120,397,blue,4);
      group(ease((p-.33)*4),()=>{
        label(90,459,"One finite panel at each positive tolerance",green);
        text(90,514,"The panel may grow as the tolerance shrinks.",35,ink);
      });
      note("Corollary 2    ·    Compact tasks, continuous data, maximum norm and the mixture criterion.");
      return;
    }
    title("Which fixed panels suffice?");
    label(90, 207, "Same observations", gold);
    label(765, 207, "Target separation", orange);
    const y = 369,
      x = 285,
      D = k < 8 ? 1 : k === 8 ? 1.17 : mix(1.17, 0.66, m);
    dot(x, y, 42, gold, bg, 3);
    eq(x, y + 10, "y", gold, 30, "middle");
    for (const s of [-1, 1]) {
      const X = 943 + s * 134 * D,
        c = s === 1 ? green : blue;
      line(x + 48, y, 533, y + s * 63, grid, 2);
      line(533, y + s * 63, X, y + s * 63, grid, 2);
      line(X, y + s * 63, X, y, grid, 2);
      group(0.17, () => dot(X, y, 134, c, c));
      dot(X, y, 134, c, "none", 2);
      dot(X, y, 8, c);
    }
    if (k === 9 && D < 1) dot(943, y, 9, ink);
    eq(285, 540, "O(j) = O(k)", gold, 30, "middle");
    eq(
      943,
      559,
      k < 8 || D === 1 ? "Δ compared with 2ε" : D > 1 ? "Δ ≥ 2ε" : "Δ < 2ε",
      D > 1 ? red : green,
      31,
      "middle",
    );
    note(
      k === 6
        ? "Assume dense features and hypernetworks dense in continuous coefficient maps."
        : k === 7
          ? "Compact task and input spaces, continuous observations and targets, maximum norm."
          : k === 8
            ? "A pair this far apart rules out error strictly below ε."
            : "Section 5    ·    If every equal-reading pair passes, a finite feature bank suffices.",
    );
  }
  function editing() {
    if (k <= 6) {
      title(
        k === 2
          ? "Read one number at each tip"
          : k === 3
            ? "Hide one measurement"
            : "Replace u and preserve v",
      );
      const edited = k >= 4,
        u = edited ? (k === 4 ? mix(0.9, 0.5, m) : 0.5) : 0.9,
        v = 0.7;
      for (let j = 0; j < 2; j++) {
        const X = 107 + 607 * j,
          Y = 485,
          W = 419,
          H = 233,
          c = j ? green : edited ? orange : gold;
        const z = j ? v : u;
        label(X, 211, j ? "Second segment" : "First segment", c);
        line(X, Y - H - 8, X, Y, dim);
        line(X, Y, X + W + 15, Y, dim);
        const ray = (a, col, w = 4) =>
          curve((x) => [X + x * W, Y - H * max(0, (1 + a) * x - 1)], 0, 1, col, w);
        if (!j && edited) ray(0.9, grid, 3);
        if (j && k === 6) {
          ray(v - .1, dim, 2);
          ray(v + .1, dim, 2);
          text(X + W - 92, Y - H * (v+.1) - 18, "± 0.10", 24, green);
        }
        if (!j && k === 3) {
          ray(1, orange);
          ray(0, blue);
          eq(X + W + 19, Y - H + 8, "1", orange, 25);
          eq(X + W + 19, Y + 8, "0", blue, 25);
        } else {
          ray(z, c, 5);
          dot(X + W, Y - H * z, 8, c);
          eq(X + W + 19, Y - H * z + 7, j ? "v" : edited ? "q" : "u", c, 26);
        }
        eq(
          X,
          Y + 65,
          k === 5 || k === 6
            ? j
              ? "β = (1 + v) / (1 + q)"
              : "α = 1 + q"
            : j
              ? "max(0, (1 + v)x − 1)"
              : edited
                ? "max(0, (1 + q)x − 1)"
                : "max(0, (1 + u)x − 1)",
          ink,
          26,
        );
      }
      note(
        k === 2
          ? "At x = 1 the two responses give u and v."
          : k === 3
            ? "A copy can miss by at least 0.50 even if the second reading is exact."
            : k === 4
              ? "The request supplies q = 0.50. Only the second reading is needed."
              : k === 5
                ? "Output = max(0, α(x₁ + βx₂) − 1)"
                : "Two segments    ·    Copy 0.10    /    Edit 0.10    /    The second reading still matters.",
        k === 3 ? red : ink,
      );
      return;
    }
    title(
      k === 7
        ? "Now include the product"
        : k <= 9
          ? "How much uncertainty survives a copy?"
          : "An edit removes one source of uncertainty",
    );
    if (k === 11) {
      for (const [x,s,c] of [[91,"Subject",dim],[605,"Copy",gold],[921,"Edit",green]]) label(x,242,s,c);
      for (const [y,name,copy,edit] of [[334,"Two segments","0.10","0.10"],[451,"With the product","0.38","0.15"]]) {
        text(91,y,name,36,ink);
        eq(605,y,copy,gold,39);
        eq(921,y,edit,green,39);
      }
      line(90,382,1170,382,grid);
      eq(921,518,"0.10 + 0.05",green,27);
      note("Both edits drop one probe. Only the product makes the two errors add.");
      return;
    }
    const edit = k === 10 && p >= .48,
      first = edit ? 0.5 : 0.8;
    if (k === 7) {
      column(96, 238, "Copy coefficients", "(v, u, uv)", gold, 42);
      column(720, 238, "Edited coefficients", "(v, q, qv)", green, 42);
      eq(640, 446, "1 + v + u + uv = (1 + u)(1 + v)", ink, 38, "middle");
      note("Bilinear example   ·   Evaluate on the all-ones matrix at zero offset.");
      return;
    }
    const X = 87,
      Y = 447,
      A = edit ? 2.7 : 3.24,
      B = edit ? 3 : 4;
    const fmt = (a) => (a === 1 ? "1" : num(a));
    label(X, 224, edit ? "Fixed request  q = 0.50" : "Both readings  0.90 ± 0.10", edit ? green : gold);
    label(689, 224, "Output at the all-ones input", dim);
    for (const upper of [0, 1]) {
      const x = upper ? (edit ? 0.5 : 1) : first,
        y = upper ? 1 : 0.8,
        Yi = 299 + 73 * upper;
      eq(X, Yi, "(1 + " + fmt(x) + ")(1 + " + fmt(y) + ")", ink, 33);
      eq(689, Yi, "= " + num((1 + x) * (1 + y)), upper ? orange : blue, 35);
    }
    line(109, Y + 40, 1133, Y + 40, grid, 4);
    dot(109, Y + 40, 9, blue);
    dot(1133, Y + 40, 9, orange);
    const reveal = k === 8 ? 0 : ease((p - 0.05) / 0.43);
    group(reveal, () => {
      line(621, Y + 11, 621, Y + 69, green, 3);
      dot(621, Y + 40, 10, green);
      text(621, Y + 107, "Midpoint  " + num((A + B) / 2), 28, green, "middle", 700);
      eq(365, Y + 13, num((B - A) / 2), blue, 28, "middle");
      eq(878, Y + 13, num((B - A) / 2), orange, 28, "middle");
    });
    note(
      k === 8
        ? "Both corners are possible at the same readings."
        : k === 9
          ? "The distance is 0.76. Any shared answer must lose at least 0.38."
          : k === 10
            ? edit ? "The request fixes u. Only v can vary." : "Center the product itself. The midpoint of [0.64, 1] is 0.82."
            : "Theorem 6    ·    Copy 0.38    /    Edit 0.15    /    No first probe needed for the edit.",
      k >= 10 ? green : ink,
    );
  }
  function scope() {
    title(k <= 4 ? "Where the argument comes from" : "What the bounds tell us");
    const readings = [
      [
        "Recovery from observations",
        "Optimal recovery and Lipschitz extension",
        "Traub, Wasilkowski & Woźniakowski   ·   McShane   ·   Whitney",
      ],
      [
        "Choosing parameters continuously",
        "Nonlinear widths and parameter selection",
        "DeVore, Howard & Micchelli   ·   Kainen, Kůrková & Vogt",
      ],
      ["Samples to coefficients", "Operator approximation", "Chen & Chen   ·   DeepONet"],
      ["Coefficients as weights", "Generating network layers", "HyperDeepONet   ·   Sections 3.3 and 4.1"],
      ["Spectral approximation", "The two-sided linear optimum", "Sou and Rantzer   ·   Proposition 3.1 and Theorem 3.1"],
      ["Nonlinear widths", "Why continuous coding cannot improve the linear value", "Borsuk–Ulam on the leading singular directions   ·   Section 6"],
      [
        "Noiseless width threshold",
        "A projection transmitted through a short code",
        "Robert Jenkinson Alvarez   ·   Proposition 27",
      ],
      [
        "The reduction",
        "Encode H(P)x. Decode by multiplying by H(P)ᵀ.",
        "Worst quadratic error equals the operator norm of HᵀH − P.",
      ],
      [
        "The finite mixture criterion",
        "Fix the behaviors. Vary the proportions.",
        "The mixture cost is the sharp penalty relative to free mixing.",
      ],
      [
        "Choosing signs",
        "One square for every blend of a list of squares",
        "The worst list of three directions costs three quarters.",
      ],
      [
        "Established here",
        "Best possible errors under stated assumptions",
        "Analytic proofs and a companion index of Lean results",
      ],
      [
        "Questions for experiments",
        "What does the training procedure find?",
        "Optimization   ·   Sample efficiency   ·   Generalization",
      ],
    ];
    for (let j = 0; j < 2; j++) {
      const y = 217 + j * 190,
        [category, topic, ref] = readings[(k - 1) * 2 + j];
      group(j ? 0.25 + 0.75 * ease((p - 0.25) * 4) : 1, () => {
        label(87, y, category, j ? blue : gold);
        text(87, y + 57, topic, 35, ink, "start", 700);
        text(87, y + 103, ref, 25, dim);
      });
    }
    note(
      [
        "",
        "The distinction between individual and continuous choices has a history.",
        "Prior work already interprets generated coefficients as weights.",
        "Theorem 2    ·    Linear maps attain the bound even among nonlinear continuous codes.",
        "The scalar lower bound follows from this projection result.",
        "Theorems 1 and 3    ·    A general criterion and one exact calculation.",
        "An existence theorem leaves the training problem open.",
      ][k],
    );
  }
  function closing() {
    if (k === 3) {
      title("One test for an entire family of output models");
      const q = [.38+.23*cos(PI*2*p),.30+.16*sin(PI*2*p)];
      triangle([...q,1-q[0]-q[1]]);
      column(665,246,"Every finite list","All convex mixtures",gold,34);
      column(665,404,"Every positive tolerance","One continuous rule",green,34);
      note("When every list passes, the readings are the only limit on uniform accuracy.");
      return;
    }
    if (k === 4) {
      const a = 0.56 + PI * ease(p / 0.78),
        X = 348,
        Y = 368,
        R = 165;
      title("One line, two directions");
      ring(X, Y, R);
      axis(X, Y, R, a);
      unit(X, Y, R, a);
      column(686, 261, "One square", "Worst error  1", red, 37);
      column(686, 425, "Two squares", "Worst error  0", green, 37);
      note("Same observation. One more square.", green);
      return;
    }
    title("Before you train a larger hypernetwork");
    const tests = [
      "Can one answer serve both tasks?",
      "Can the output model express it?",
      "Can the weights vary continuously?",
    ];
    for (let i = 0; i < 3; i++) {
      const y = 254 + i * 113;
      group(i === 0 ? 1 : k === 1 ? 0.22 : 0.22 + 0.78 * ease((p - [0, 0.18, 0.52][i]) / 0.16), () => {
        text(87, y, names[i], 32, color[i], "start", 700);
        text(463, y, tests[i], 32, ink);
        if (i < 2) line(87, y + 48, 1174, y + 48);
      });
    }
    note(
      k === 1
        ? "Start with the pair that puts the most pressure on your measurements."
        : "Change the probes, the output model or the weight coordinates to address the failure.",
    );
  }

  function draw(cue, seconds, picture = "") {
    chapter = cue.chapter;
    k = Number(cue.id.split(".")[1]);
    figure = picture;
    t = max(0, seconds - cue.start);
    p = clamp(t / (cue.end - cue.start));
    m = ease(t / 1.3);
    svg =
      '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1280 720" width="1280" height="720">';
    rect(0, 0, 1280, 720, bg);
    if (chapter === 1 && k <= 26) {
      // Anchor opening reveals to speech, excluding the lead and tail pauses.
      if (k <= 6 && cue.speech < cue.stop) p = clamp((seconds - cue.speech) / (cue.stop - cue.speech));
      introduction(k, p, tools);
      return svg + "</svg>";
    }
    if (chapter === 1) k -= 26;
    if (chapter === 10 && k === 1) {
      introduction(18, p, tools, true);
      return svg + "</svg>";
    }
    label(66, 50, "MUAT    /    PAPER 1", gold);
    text(257, 50, "§ " + chapter + "    " + cue.title, 22, dim, "start", 700);
    for (let j = 1; j <= 12; j++)
      rect(992 + j * 18, 39, 13, 5, j === chapter ? gold : j < chapter ? dim : grid, 2);
    const chapters = [opening, errors, mixtures, recovery, affine, sizing, squares, factors, means, editing, scope, closing];
    chapters[chapter - 1]();
    return svg + "</svg>";
  }
  return { draw, fingerprintModel, prefixQueries };
})();
if (typeof module !== "undefined") module.exports = film;
