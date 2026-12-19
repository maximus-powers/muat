// Run with Node alone. The animated player and the MP4 share this renderer.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { draw, fingerprintModel, prefixQueries } = require("./drawing.js");

const script = readFileSync(join(__dirname, "SCRIPT.md"), "utf8");
const turns = [];
let chapter, title, index;
for (const line of script.split("\n")) {
  if (line.startsWith("## ")) {
    const [, number, name] = line.match(/^## (\d+)\. (.+)$/);
    chapter = Number(number);
    title = name;
    index = 0;
  } else if (line.startsWith("- ")) {
    const id = chapter + "." + String(++index).padStart(2, "0");
    turns.push({ id, chapter, title, start: 8, end: 18 });
  }
}
assert.equal(turns.length, 181);
for (const cue of turns) {
  for (const seconds of [8, 9, 12.5, 14, 16.5, 18]) {
    const svg = draw(cue, seconds);
    assert.match(svg, /viewBox="0 0 1280 720"/, cue.id);
    assert.doesNotMatch(svg, /NaN|Infinity|undefined/, cue.id);
    if (seconds === 18) {
      // Revisiting a shot after a seek must not depend on the last frame.
      draw(turns[0], 12);
      assert.equal(draw(cue, seconds), svg, cue.id);
    }
  }
}
function close(x, y) {
  assert.ok(Math.abs(x - y) < 1e-10, x + " differs from " + y);
}
// In hundredths, the five endpoint comparisons have exact integer answers.
// All breakpoints are integers, so the endpoint errors cover the entire graph.
for (const [scale, edit, tail, recover, raw, weights, heights, output] of [
  [1, 0, 0, 0, [80, -130, 20], [80, -130, 20], [0, 80, 30, 0], [0, 80, 30, 0]],
  [2, 0, 0, 0, [40, -260, 10], [80, -130, 20], [0, 80, 30, 0], [0, 80, 30, 0]],
  [2, 1, 0, 0, [40, -260, 10], [80, -70, -100], [0, 80, 30, 0], [0, 80, 90, 0]],
  [2, 0, 0.7, 0, [40, -260, 45], [80, -130, 20], [0, 80, 30, 70], [0, 80, 30, 0]],
  [2, 0, 0.7, 1, [40, -260, 45], [80, -130, 90], [0, 80, 30, 70], [0, 80, 30, 70]],
]) {
  const model = fingerprintModel(0.8, 0.3, scale, edit, tail, recover);
  for (const i of [0, 1, 2]) {
    const factor = i === 1 ? 1 / scale : scale;
    close(model.raw[i][0], factor);
    close(model.raw[i][1], -i * factor);
    close(100 * model.raw[i][2], raw[i]);
    close(100 * model.W[i], weights[i]);
  }
  for (const x of [0, 1, 2, 3]) {
    close(100 * model.F(x), heights[x]);
    close(100 * model.G(x), output[x]);
  }
}
// Verify the rendered states as well as the arithmetic used to draw them.
const endFrame = id => draw(turns.find(cue => cue.id === id), 18);
assert.ok(endFrame("5.13").includes("(0.80, −1.30, 0.20)"));
assert.ok(endFrame("5.15").includes("g(2) = 0.90"));
assert.ok(endFrame("5.16").includes("Δ = 0.70"));
assert.ok(endFrame("5.17").includes("(0.80, −1.30, 0.90)"));
assert.ok(endFrame("6.20").includes("1.60 + 3.00 = 4.60"));
assert.match(endFrame("6.21"), /Backward pass/);

// The same two scores place both models on a single unit square.
const word = endFrame("5.19");
assert.match(word, /Written input/);
assert.match(word, /Spoken input/);
assert.match(word, /blue/);
const shared = endFrame("5.20");
for (const label of ["Illustrative scores", "Text model", "Audio model",
  "Score for “blue” on “blue”", "Score for “blue” on “red”", "(0.90, 0.10)", "(0.80, 0.20)"]) {
  assert.ok(shared.includes(label), label);
}
for (const [a,b] of [[0.9,0.1],[0.8,0.2]]) {
  assert.ok(shared.includes('<circle cx="' + (816 + 340*a) + '" cy="' + (532 - 340*b) + '"'));
}
assert.notEqual(draw(turns.find(t => t.id === "5.20"), 9), shared);

// Exhaust every six-bit answer string, including leading zeroes.
for (let n = 0; n < 64; n++) {
  const bits = n.toString(2).padStart(6, "0");
  for (const [depth, count] of [[1, 6], [6, 63], [2, 9]]) {
    const rounds = prefixQueries(bits, depth);
    assert.equal(rounds.length, 6 / depth);
    assert.equal(new Set(rounds.flat()).size, count);
    rounds.forEach((queries, i) => {
      const base = bits.slice(0, i * depth);
      assert.ok(queries.every(q => q.startsWith(base) && q.length < base.length + depth));
      assert.equal(queries.length, 2 ** depth - 1);
    });
  }
}
console.log(turns.length + " cues, five ReLU comparisons and 64 prefix paths passed");

// The recorded vector comes from the two hidden units, before summation.
const { probeExample } = require("./intro.js");
const example = probeExample();
assert.deepEqual(example.hidden(-1), [0.8, 0]);
assert.deepEqual(example.hidden(1), [0, 0.4]);
assert.deepEqual(example.weights, [0.8, 0.4]);
for (let i = -100; i <= 100; ++i) {
  const x = i/100, expected = i < 0 ? -8*i/1000 : 4*i/1000;
  close(example.subject(x), expected);
  close(example.output(x), expected);
}
const opening = (n, p) => draw({...turns[n-1], speech:9, stop:17}, 9+p*8);
const checkText = (n, words) => {
  for (const word of words) assert.ok(opening(n, 1).includes(">"+word+"<"), word);
};
checkText(1, ["How many probes", "for an exact copy?"]);
checkText(2, ["Fingerprint", "Merge", "Edit", "Text model", "Audio model"]);
checkText(3, ["Subject model", "Hidden activations", "[0.8, 0]", "[0, 0.4]"]);
checkText(4, ["Subject model", "Hidden activations", "[0.8, 0]", "[0, 0.4]",
  "Hypernetwork", "[0.8, 0.4]", "Output model", "[ReLU(−x), ReLU(x)]"]);
checkText(5, ["x = −0.5", "Subject model", "Output model"]);
assert.equal(opening(5, 1).match(/>0\.4</g).length, 2);
checkText(6, ["A Meta Universal Approximation Theorem", "Continuous weight generation", "Arbitrary accuracy"]);
for (let n=1; n<=6; ++n) {
  assert.equal(opening(n, 0), opening(n, -.1), "hold lead");
  assert.equal(opening(n, 1), opening(n, 1.1), "hold tail");
  assert.notEqual(opening(n, .25), opening(n, .85));
  for (let i=0; i<=100; ++i) assert.doesNotMatch(opening(n, i/100),
    /answers|weights stay hidden|take fewer|behavior alone|NaN|undefined|Infinity/i);
}
console.log("Six opening shots and 201 subject/output comparisons passed");
