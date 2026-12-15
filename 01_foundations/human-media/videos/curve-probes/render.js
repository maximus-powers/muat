"use strict";
const { mkdirSync, writeFileSync } = require("node:fs");
const { join } = require("node:path");
const { timeline, frame } = require("./scene.js");
const [name, directory] = process.argv.slice(2);
const cues = timeline.filter(t => t.draw.startsWith(name + "."));
if (!cues.length || !directory) {
  console.error("Usage: node render.js wave|fingerprint NEW_DIRECTORY");
  process.exit(1);
}
mkdirSync(directory);
const fps = 24;
let index = 0;
for (const cue of cues) {
  const begin = Math.round(cue.start * fps);
  const end = Math.round(cue.end * fps);
  for (let i = begin; i < end; i++) {
    const path = join(directory, String(index++).padStart(5, "0") + ".svg");
    writeFileSync(path, frame(cue, i / fps));
  }
}
console.log(index, "frames at", fps, "fps");
