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
  // The dashed cell in the original 16:9 grid occupies (469,418) to (1248,698).
  // Fill it in place before expanding the diagram to show how the routes differ.
  function corner(still) {
    const zoom = k === 5 ? 0 : k === 6 ? ease(t / 1.8) : 1;
    const w = 776, h = 276;
    const scale = mix(1, 1.42, zoom);
    const left = mix(470, 640 - w * 0.71, zoom), top = mix(419, 179, zoom);
    const cyan = "#60c7db", lemon = "#f2ed42";
    if (zoom < 1) {
      group(1 - zoom, () => {
        svg += '<image width="1280" height="720" xlink:href="' + still + '"/>';
      });
    }
    if (zoom > 0) group(zoom, () => {
      title(k === 10 ? "What survives a finite panel?" : k === 11 ? "What could still go wrong?" : "Two routes to the same behavior");
      note([
        "Can the responses identify the subject model within its family?",
        "The top route specifies the target behavior for every input.",
        "The hypernetwork sees the responses and writes the weights.",
        "Compare the two routes at the output, on the same input.",
        "Yoneda uses all probes and compatible maps. This finite example needs its own proof.",
        "Even perfect observations can leave a choice of weights unresolved.",
      ][k - 6], k === 11 ? gold : ink);
    });
    svg += '<g transform="translate(' + left + " " + top + ") scale(" + scale + ')">';
    if (k === 5 && t < 1.4) {
      rect(-2, -2, w + 4, h + 4, "#0c1015", 12, ease(t / 1.4));
      text(w / 2, 165, "?", 85, lemon, "middle", 400, serif);
    } else {
      rect(-6, -6, w + 12, h + 12, "#0c1015", 9);
      rect(-2, -2, w + 4, h + 4, cyan, 12);
      rect(0, 0, w, h, "#161d26", 10);
      text(24, 35, "Meta universal approximation", 24, cyan, "start", 400, serif);
      text(w - 22, 33, "A two-probe example", 17, dim, "end");
      function net(x, y, name, col, rows) {
        rect(x - 55, y - 29, 110, 58, col, 9);
        rect(x - 53, y - 27, 106, 54, bg, 7);
        const layer = (i, n) => Array.from({length: n}, (_, j) => [x + (i - 1) * 36, y + 12 * (j - (n - 1) / 2)]);
        const pts = rows.map((n, i) => layer(i, n));
        for (let i = 1; i < 3; i++) for (const a of pts[i-1]) for (const b of pts[i]) line(...a, ...b, grid, 1.9);
        for (const a of pts.flat()) dot(a[0], a[1], 3.5, col);
        text(x, y + 52, name, 18, ink, "middle", 700);
      }
      const show = (n, at = 0) => k > n ? 1 : k < n ? 0 : ease((t - at) / 0.85);
      if (k === 5) text(388, 178, "?", 82, lemon, "middle", 400, serif);
      group(show(6), () => net(162, 88, "Subject model", cyan, [2,3,1]));
      group(show(6, 2), () => {
        arrow(38, 70, 99, 80, lemon, 2);
        arrow(38, 106, 99, 96, lemon, 2);
        text(29, 75, "p₁", 17, lemon, "end");
        text(29, 111, "p₂", 17, lemon, "end");
        arrow(162, 148, 162, 177, lemon, 2);
        rect(86, 186, 152, 49, "#303622", 24);
        eq(162, 216, "S(f)", lemon, 22, "middle");
        text(162, 259, "Probe responses", 18, ink, "middle");
      });
      group(show(7), () => {
        arrow(226, 88, 548, 88, dim, 2);
        text(388, 75, "Requested behavior", 17, dim, "middle");
        net(613, 88, "Output model", cyan, [2,3,1]);
      });
      group(show(8), () => {
        arrow(248, 208, 547, 208, cyan, 2);
        text(388, 195, "Read both responses", 17, dim, "middle");
        net(613, 208, "Hypernetwork", green, [3,4,3]);
      });
      group(show(8, 2.5), () => {
        line(673, 208, 704, 208, green, 2);
        line(704, 208, 704, 88, green, 2);
        arrow(704, 88, 676, 88, green, 2);
        text(711, 156, "weights", 14, green);
      });
      if (k === 9 || k === 11) {
        const a = clamp(t / 3);
        dot(mix(226, 548, a), 88, 5, gold);
        dot(mix(248, 547, a), 208, 5, green);
        group(ease((t - 3) / .7), () => eq(388, 149, k === 9 ? "R(H(S(f))) ≈ f" : "H continuous?", k === 9 ? green : gold, 24, "middle"));
      }
      if (k === 10) eq(388, 149, "S(f) = S(g) ⇒ f = g ?", lemon, 21, "middle");
    }
    svg += "</g>";
  }

  function opening() {
    if (k <= 3) {
      const x = 950,
        y = 348,
        r = 175,
        a = (k - 1 + p) * PI * 0.75,
        b = PI / 5;
      label(72, 205, "Meta Universal Approximation Theory", gold);
      text(68, 309, "From Observations", 72, ink, "start", 400, serif);
      text(68, 384, "to Weights", 72, ink, "start", 400, serif);
      text(73, 456, "The Cost of Continuous Weight Selection", 31, dim);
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
          "Suppose you know every output.",
          "Can you give me the weights?",
          "Can one continuous hypernetwork do it for the whole family?",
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
        ? "How much do we need to observe?"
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
        ? "The first two tests can pass while the third fails."
        : "Best worst-case error can only increase as requirements tighten.",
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
      label(798, 229, "Theorem 1    /    three sharp errors", gold);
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
        ? "Corollary 1   ·   Target aPx, both factors generated from (P, t)."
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
          : "Theorem 2    ·    Fixed n and r as L grows. The constants can depend on dimension.",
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
          ? "The slope here concerns the prediction. Theorem 2 bounds the hypernetwork."
          : k === 5 || k === 6
            ? "One admissible reading now has two incompatible targets."
            : adding
              ? "The noise is unchanged. The new panel allows a slope of eight."
              : "At a gap of 0.01, a slope of at least 80 is necessary.",
        k === 5 || k === 6 ? red : ink,
      );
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
  function affine() {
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
      ring(x, y, r);
      for (const sign of [-1, 1]) {
        unit(x, y, r, sign === 1 ? 0 : PI, blue);
        eq(x + sign * (r + 57), y + 9, sign === 1 ? "u" : "−u", blue, 32, "middle");
      }
      dot(x + r * (1 - ease(p / 0.62)), y, 10, red);
      group(ease((p - 0.48) * 5), () => text(x, y + 91, "Zero vector", 27, red, "middle", 700));
      note("Two perfect weight vectors can have a useless midpoint.", red);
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
            : "Theorem 3    ·    If every equal-reading pair passes, a finite feature bank suffices.",
    );
  }
  function editing() {
    if (k === 1) {
      panel(2);
      return;
    }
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
                : "Both weights can change while the second response stays fixed.",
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
    const edit = k >= 10,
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
            ? "Here the first value comes from the request. Only v can vary."
            : "Theorem 4    ·    Copy 0.38    /    Edit 0.15    /    No first probe needed for the edit.",
      k >= 10 ? green : ink,
    );
  }
  function scope() {
    title(k <= 3 ? "Where the argument comes from" : "What the bounds tell us");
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
        "Hold the observation and output model fixed",
        "Separate three optimal errors",
        "Measurement uncertainty   ·   Output cap   ·   Output model width",
      ],
      [
        "Change the evaluation",
        "Average over tasks at a fixed sensitivity",
        "The worst input within each task still counts.",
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
        "The scalar lower bound follows from this projection result.",
        "Theorems 1 and 2    ·    Sharp uniform errors and an asymptotic mean rate.",
        "An existence theorem leaves the training problem open.",
      ][k],
    );
  }
  function closing() {
    if (k === 3) {
      const a = 0.56 + PI * ease(p / 0.78),
        X = 348,
        Y = 368,
        R = 165;
      title("What would you change?");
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

  function draw(cue, seconds, picture = "", still = "") {
    chapter = cue.chapter;
    k = Number(cue.id.split(".")[1]);
    figure = picture;
    t = max(0, seconds - cue.start);
    p = clamp(t / (cue.end - cue.start));
    m = ease(t / 1.3);
    svg =
      '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1280 720" width="1280" height="720">';
    rect(0, 0, 1280, 720, bg);
    if (chapter === 1 && k <= 11) {
      if (k < 5) throw Error("The first four lines use the original grid footage");
      corner(still);
      return svg + "</svg>";
    }
    if (chapter === 1) k -= 11;
    label(66, 50, "MUAT    /    PAPER 1", gold);
    text(257, 50, "§ " + chapter + "    " + cue.title, 22, dim, "start", 700);
    for (let j = 1; j <= 9; j++)
      rect(995 + j * 22, 39, 16, 5, j === chapter ? gold : j < chapter ? dim : grid, 2);
    const chapters = [opening, errors, factors, means, recovery, affine, editing, scope, closing];
    chapters[chapter - 1]();
    return svg + "</svg>";
  }
  return { draw };
})();
if (typeof module !== "undefined") module.exports = film;
