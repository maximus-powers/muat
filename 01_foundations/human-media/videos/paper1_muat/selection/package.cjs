// Build offline review copies with the master, a mobile MP4 or audio-driven diagrams.
const fs = require("node:fs");
const { join } = require("node:path");
const { createHash } = require("node:crypto");
const dir = process.argv[2];
const compact = process.argv.includes("--compact");
const animated = process.argv.includes("--animated");
const read = (file) => fs.readFileSync(join(__dirname, file), "utf8");
const bytes = (file) => fs.readFileSync(join(dir, file), "base64");
const turns = JSON.parse(fs.readFileSync(join(dir, "turns.json"), "utf8"));
const id = createHash("sha256").update(JSON.stringify(turns)).digest("hex").slice(0, 16);
const cover = fs.existsSync(join(dir, "grid.jpg")) ? ' poster="data:image/jpeg;base64,' + bytes("grid.jpg") + '"' : "";
const track = animated
  ? '<div id="stage"><video id="archive" muted playsinline preload="auto" src="data:video/mp4;base64,' +
    bytes("opening.mp4") + '"></video><div id="frame" hidden></div><img id="cover" alt="The four cells of Figure 1, with the lower right corner open." hidden><button type="button" id="play">▶ Play</button></div>' +
    '<audio id="media" controls aria-label="Film narration" preload="metadata" src="data:audio/ogg;base64,' +
    bytes("voice.ogg") + '"></audio>'
  :
  '<div id="stage"><video id="media" controls playsinline preload="metadata"' + cover + ' src="data:video/mp4;base64,' +
  bytes(compact ? "mobile.mp4" : "paper1.mp4") +
  '"><track kind="captions" label="English" srclang="en" src="data:text/vtt;base64,' +
  bytes("paper1.vtt") +
  '"></video></div>';
const html = read("review.html")
  .replace("/* VERSION */", id)
  .replace("/* DRAWING */", () => animated ? read("drawing.js") : "")
  .replace("/* STILL */", () => JSON.stringify(animated ? "data:image/jpeg;base64," + bytes("grid.jpg") : ""))
  .replace("/* FIGURE */", () => JSON.stringify(animated ? "data:image/png;base64," + bytes("figure.png") : ""))
  .replace("/* CUES */", () => JSON.stringify(turns).replaceAll("<", "\\u003c"))
  .replace("<!-- MEDIA -->", () => track);
new Function(html.split("<script>").at(-1).split("</script>")[0]); // Verify generated syntax.
fs.writeFileSync(join(dir, animated ? "animation.html" : compact ? "inline.html" : "paper1_review.html"), html);
