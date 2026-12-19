"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { timeline, frame } = require("./scene.js");
const { subject: f, envelope, probeCounts, probeSites, outputs, activations, wave } = require("./curves.js");

test("more readings keep earlier probes and tighten the slope bounds", () => {
  let pins = [], previous;
  const eps = 1e-12;
  for (const n of probeCounts) {
    const xs = probeSites(n);
    assert.ok(pins.every(x => xs.includes(x)));
    const bounds = envelope(xs, xs.map(f), 3, 0, 1.15);
    for (const x of xs) assert.ok(Math.abs(bounds.upper(x) - bounds.lower(x)) < eps);
    for (let i = 0; i <= 2400; ++i) {
      const x = i / 2400;
      assert.ok(bounds.lower(x) <= f(x) + eps && bounds.upper(x) >= f(x) - eps);
      if (previous) {
        assert.ok(bounds.lower(x) >= previous.lower(x) - eps);
        assert.ok(bounds.upper(x) <= previous.upper(x) + eps);
      }
    }
    previous = bounds;
    pins = xs;
  }
});

test("a half turn preserves outputs and reverses signed activations", () => {
  for (let angle = 0; angle < 360; ++angle) {
    const [a, b] = activations(angle);
    for (const i of [0, 1]) {
      assert.ok(Math.abs(outputs(angle)[i] - outputs(angle + 180)[i]) < 1e-12);
      assert.ok(Math.abs(activations(angle)[i] + activations(angle + 180)[i]) < 1e-12);
    }
    for (let x = 0; x <= 360; x += 15) {
      const r = x * Math.PI / 180;
      const hidden = a * Math.cos(r) + (Math.SQRT2 * b - a) * Math.sin(r);
      assert.ok(Math.abs(hidden ** 2 - wave(angle)(x)) < 1e-12);
    }
  }
});

test("every reveal has a narration cue and finite SVG coordinates", () => {
  assert.equal(timeline.length, 26);
  for (const cue of timeline) {
    assert.ok(cue.start <= cue.speech && cue.speech < cue.stop && cue.stop <= cue.end);
    for (const f of [0, 0.1, 0.3, 0.5, 0.75, 0.95, 1]) {
      const svg = frame(cue, cue.start + f * (cue.end - cue.start));
      assert.match(svg, /^<svg .*<\/svg>$/s);
      assert.doesNotMatch(svg, /NaN|undefined|Infinity/);
    }
  }
});

test("each reading pause holds the finished picture for one extra second", () => {
  const pauses = timeline.filter(cue => cue.stillFrame != null);
  assert.equal(pauses.length, 7);
  for (const cue of pauses) {
    const start = cue.stillFrame / 24;
    assert.ok(start >= cue.stop && start + 1 <= cue.end - 0.25);
    const original = { ...cue, stillFrame: undefined, end: cue.end - 1 };
    const still = frame(original, start);
    for (let offset = 0; offset <= 24; offset++) {
      assert.ok(frame(cue, (cue.stillFrame + offset) / 24) === still, cue.id);
    }
    assert.ok(frame(cue, cue.end - 0.125) === frame(original, original.end - 0.125), cue.id);
  }
});

test("the same eight topics stay visible while the active question changes", () => {
  const { labels, ink } = require("./guide.js");
  assert.equal(labels.length, 8);
  for (const cue of timeline) {
    const svg = frame(cue, cue.speech + 0.5);
    const chapter = Number(cue.id.split(".")[0]);
    for (const [i, label] of labels.entries()) {
      const tag = svg.match(new RegExp('<text [^>]*>' + label + '</text>'));
      assert.ok(tag, label);
      assert.equal(tag[0].includes('font-weight="600"'), chapter === i + 1);
    }
    assert.ok(svg.includes('stroke="' + ink[chapter - 1] + '" stroke-width="3.2"'));
  }
});

test("the hook uses the whole frame until the overview introduces the guide", () => {
  const { paint } = require("./kit.js");
  const { guided, labels } = require("./guide.js");
  const picture = paint(d => d.text(640, 360, "What can two probes tell us?"));
  assert.equal(guided(picture, 1, -1 / 24), picture);
  const opening = guided(picture, 1, 0);
  for (const label of labels) assert.ok(!opening.includes(">" + label + "<"));
  const transition = guided(picture, 1, 0.16);
  assert.match(transition, /<g opacity="0.5">/);
  for (const label of labels) assert.ok(transition.includes(">" + label + "<"));
  assert.equal(guided(picture, 1, 0.32), guided(picture, 1));
});
