"use strict";
const { C } = require("./kit.js");

function hyper(d, x, y, s = 1, c = C.green) {
  d.net(x, y, 46 * s, 34 * s, c, [2, 3, 2], 7 * s);
}
function weights(d, x, y, s = 1, c = C.violet, n = 3) {
  for (let i = 0; i < n; i++) d.dot(x, y + (i - (n - 1) / 2) * 30 * s, 8 * s, C.bg, c, 3);
}
/* The two questions of the film: gold for what the fingerprint must tell apart, green
   for what a continuous choice of weights must remember. */
function twoQuestions(d, left, right, y = 290) {
  d.fade(left, () => {
    d.mark(296, y, C.gold, 14);
    d.mark(364, y, C.gold, 14);
    d.text(330, y + 102, "What must the fingerprint", 34, C.gold, "i");
    d.text(330, y + 146, "tell apart?", 34, C.gold, "i");
  });
  d.fade(right, () => {
    hyper(d, 880, y, 1.05);
    d.arrow(948, y, 1008, y, C.slate, 3);
    weights(d, 1034, y, 1);
    d.text(950, y + 102, "What must a continuous choice", 34, C.green, "i");
    d.text(950, y + 146, "of weights remember?", 34, C.green, "i");
  });
}

module.exports = { hyper, twoQuestions };
