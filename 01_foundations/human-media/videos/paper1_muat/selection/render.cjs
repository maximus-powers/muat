// Node 20. Render just the frames that change. Preserve 24 Hz timing even
// through long holds, chapter boundaries and the final frame.
const { readFileSync, writeFileSync, mkdirSync, existsSync } = require("node:fs");
const { join } = require("node:path");
const { createHash } = require("node:crypto");
const { Resvg } = require("@resvg/resvg-js");
const { draw } = require("./drawing.js");
const folder = process.argv[2] || "../out";
const width = Number(process.env.WIDTH || 1920);
const fps = 24;
const turns = JSON.parse(readFileSync(join(folder, "turns.json"), "utf8"));
const figure = turns.some(t => t.chapter === 2)
  ? "data:image/png;base64," + readFileSync(join(folder, "figure.png"), "base64")
  : "";
const dir = join(folder, "frames");
mkdirSync(dir, { recursive: true });
const font = { defaultFontFamily: "Lato" };
function paint(svg, file) {
  // An embedded PNG may contain "NaN" by chance in its Base64 payload.
  const geometry = figure ? svg.replace(figure, "") : svg;
  if (/NaN|undefined|Infinity/.test(geometry)) throw Error("Invalid geometry in " + file);
  const resvg = new Resvg(svg, { fitTo: { mode: "width", value: width }, font });
  writeFileSync(file, resvg.render().asPng());
}
let frames = 0,
  unique = 0,
  previous = "",
  held = 0,
  concat = "ffconcat version 1.0\n";
function flush() {
  if (!previous) return;
  concat +=
    "file frames/" +
    previous +
    ".png\noption framerate " +
    fps +
    "\nduration " +
    (held / fps).toFixed(9) +
    "\n";
  held = 0;
}
for (const turn of turns) {
  if (process.env.STILLS) {
    for (const part of process.env.STILLS.split(",")) {
      const svg = draw(turn, turn.start + Number(part) * (turn.end - turn.start), figure);
      paint(svg, join(dir, turn.id + "-" + part + ".png"));
    }
    continue;
  }
  if (Math.round(turn.start * fps) !== frames) throw Error("Gap at " + turn.id);
  for (; frames < Math.round(turn.end * fps); frames++) {
    const svg = draw(turn, frames / fps, figure);
    const hash = createHash("sha256")
      .update(width + svg)
      .digest("hex")
      .slice(0, 24);
    if (hash !== previous) {
      flush();
      previous = hash;
      const file = join(dir, hash + ".png");
      if (!existsSync(file)) paint(svg, file);
      unique++;
    }
    held++;
  }
  console.log(turn.id, frames, unique);
}
if (!process.env.STILLS) {
  flush();
  concat += "file frames/" + previous + ".png\noption framerate " + fps + "\n";
  writeFileSync(join(folder, "frames.ffconcat"), concat);
  writeFileSync(join(folder, "count.txt"), frames + "\n");
}
