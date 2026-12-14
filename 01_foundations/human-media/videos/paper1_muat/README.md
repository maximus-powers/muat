# From Observations to Weights

*The Cost of Continuous Weight Selection* · MUAT Paper 1

[Read the timed script](selection/SCRIPT.md) · [Read the corresponding manuscript](https://github.com/maximus-powers/muat/blob/ae472b1055d83c8e9d3dc1f6bd0b6af6ed68d0d6/05_papers/paper1_muat/main.pdf)

One arrow makes half a turn. Its projection matrix returns to its starting
value. What happens to the weights? The film starts with that question and
uses the paper’s nine sections to decide which part of a proposed experiment
needs to change. Figure 1 is taken directly from page 2.

| Time | Section | Question |
| --- | --- | --- |
| 00:00 | 1 | Why can the decoder know every answer and still fail? |
| 01:46 | 2 | What do observation, representation and selection each cost? |
| 02:55 | 3 | When does adding rows to the receiver help? |
| 05:11 | 4 | How can a hundred test cases miss the worst error? |
| 06:49 | 5 | Which probe makes the desired tolerance attainable? |
| 08:24 | 6 | When can we blend weights without paying extra error? |
| 09:50 | 7 | Which measurement does an edit let us drop? |
| 11:27 | 8 | What follows from earlier work, and what do the bounds establish? |
| 12:19 | 9 | What should we change before training? |

## Review the film

Open `paper1_review.html` in a browser. The video and script are embedded.
Tap a timestamp to play a line. Editing pauses playback. Clear a line to
propose a cut, use **Restore** to undo a change, or leave a section note.
**Follow** returns to the line being spoken.

**Copy feedback** copies the changed lines with their originals, timestamps
and section notes. **Save edits** writes the same feedback to Markdown.
**Save script** exports a clean revised script. Changes stay in that browser
when it permits local storage. Export them before changing devices or closing
a private session. The recorded voice stays fixed during review.

The earlier 36-minute [Manim film](MANIM.md) and its renderer remain
available for the longer companion material. Its chapter and theorem numbers
belong to the earlier manuscript.

## Build on a CPU

Use Python 3.12, Node 20, FFmpeg with libx264 and libopus, eSpeak NG,
Lato, Nimbus Roman and DejaVu Sans. The renderer uses the same SVG drawing
code for the MP4 and for a compact audio-driven player. No text leaves the
render environment. Keep the voice files and all renders outside Git.

From this directory, in a dedicated virtual environment, set up the renderer
and extract the figure from the pinned paper revision. Fetch the revision
first if your checkout lacks it.

```bash
mkdir -p out/models out/node
export NODE_PATH="$PWD/out/node/node_modules"
npm install --prefix out/node --no-audit --no-fund @resvg/resvg-js@2.6.2
python -m pip install kokoro-onnx==0.5.0 onnxruntime==1.32.0 numpy==2.5.5 \
  pymupdf==2.2 pillow==13.0.0
base=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
for file in kokoro-v1.0.onnx voices-v1.0.bin; do
  curl -fsSL "$base/$file" -o "out/models/$file"
done
paper=ae472b1055d83c8e9d3dc1f6bd0b6af6ed68d0d6
git show "$paper:05_papers/paper1_muat/main.pdf" > out/manuscript.pdf
python selection/figure.py out/manuscript.pdf out/figure.png
```

The narration uses Kokoro’s `am_michael` voice. The script checks the model
hashes, caches takes by voice, speed and spoken text, and aligns line
boundaries to 24 frames per second. Changing prose preserves the drawing
assigned to each line. When adding or cutting lines, update the corresponding
indices in `selection/drawing.js` and the section counts in `read_script`.

```bash
python selection/narrate.py out/models --out out
cp out/SCRIPT.md selection/SCRIPT.md
selection/encode.sh "$PWD/out"
node selection/package.cjs out
python selection/verify.py out
```

This writes a 1080p MP4 with chapter markers and selectable English
subtitles, a standalone review page, a cue sheet and SRT and VTT captions.
For the smaller edition, encode Opus and build the animated page.

```bash
ffmpeg -v error -y -i out/narration.wav -c:a libopus -b:a 24k \
  -vbr on -application voip -ac 1 -ar 24000 out/voice.ogg
node selection/package.cjs out --compact
```

To exercise seeking, playback, local edits, export and restore at both
desktop and phone widths, use an installed Chromium executable.

```bash
npm install --prefix out/node --no-audit --no-fund puppeteer-core@24.19.0
export CHROMIUM=/usr/bin/chromium-headless-shell
node selection/test_review.cjs out/paper1_review.html
node selection/test_review.cjs out/inline.html
```
