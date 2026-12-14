# From Observations to Weights

*The Cost of Continuous Weight Selection* · MUAT Paper 1

[Timed script](selection/SCRIPT.md) · [Manuscript](https://github.com/maximus-powers/muat/blob/ae472b1055d83c8e9d3dc1f6bd0b6af6ed68d0d6/05_papers/paper1_muat/main.pdf) · [Earlier full cut](https://github.com/maximus-powers/muat/tree/4e9d7847c96b10fc512e376ff50ae20d0abd6257/01_foundations/human-media/videos/paper1_muat) · [Manim source](MANIM.md)

How many questions would you have to ask a neural network before you
could build a working copy? Could editing it take fewer questions?

The opening grid connects universal approximation and the Yoneda lemma.
In the lower right, a hypernetwork reads the subject model's responses
and generates weights for the output model. The two slopes illustrate
how a request can change which probes matter. The half-turn then shows
why even perfect observations can leave a continuous generator unable
to choose a single weight vector. Orpheus **Zac** narrates the film.

## Review Section 1

This standalone cut runs 4 minutes 14 seconds. The timecodes for Sections
2–9 in the script still refer to the previous full recording.

| Start | Topic |
| --- | --- |
| 00:00 | How many questions would it take to make a copy? |
| 00:28 | The Meta Universal Approximation Theorem |
| 00:40 | Functions and external probes |
| 01:33 | Two independent slopes, two different requests |
| 02:06 | A test before training |
| 02:31 | What changes when we generate different weights? |
| 02:47 | A half-turn on the unit circle |

Open `animation.html` for the smaller review copy or `paper1_review.html`
for the 1080p MP4 with captions. Tap a timestamp to play a line.
Editing pauses the narration. Clear a line to suggest a cut or choose
**Restore** to undo it. Add section comments under **Notes**.

Edits stay in the current browser. Use **Copy feedback for chat** and
paste the result in the conversation, or attach the Markdown file from
**Save edits**. **Save script** exports the revised narration alone.
Export before switching devices or closing a private or embedded viewer.

## Build a single section

Run these commands here with Python 3.12, Node 20, FFmpeg with libx264
and AAC, Lato, Nimbus Roman and DejaVu Sans. Keep rendered media, model
checkpoints and recordings outside Git.

```bash
mkdir -p out/node
export NODE_PATH="$PWD/out/node/node_modules"
npm install --prefix out/node --no-audit --no-fund @resvg/resvg-js@2.6.2 puppeteer-core@24.19.0
python -m pip install numpy pillow pymupdf==1.26.6
```

Edit the selected heading in [the script](selection/SCRIPT.md). The
renderer reads the text under that heading and computes local timecodes
from the recordings. For a new or removed line, update the scene cues
and the matching entry in `TURN_COUNTS`. Only Section 2 needs the paper
figure, supplied as `figure.png` in its output directory or via an
absolute `PAPER_PDF` environment variable.

The private `paper1-film` volume contains the earlier recordings in
`tts/selection-zac` and the selected opening takes in `tts/intro-probes`.
Use a writable copy of the takes. Each file is keyed by voice and
pronunciation. An unchanged line reuses its existing audio.

```bash
section=1
takes="$PWD/out/takes"
mkdir -p "$takes"
cp /vol/tts/intro-probes/* "$takes/"
# For an edit with new words, first generate the missing recordings.
# python selection/record.py "$MODEL" "$takes" --section "$section"
PREVIEW_ONLY=1 bash selection/section.sh "$section" "$takes" out/sections
```

The preview writes the narration, local script, captions and a
self-contained animated player in `out/sections/01`. Omit
`PREVIEW_ONLY=1` for the MP4 and its editable player. Each section has
its own directory, and rendered frames are reused by image hash.

```bash
bash selection/section.sh "$section" "$takes" out/sections
python selection/test_sections.py
export CHROMIUM=/usr/bin/chromium-headless-shell
node selection/test_review.cjs out/sections/01/animation.html
node selection/test_review.cjs out/sections/01/paper1_review.html
```

The optional recorder uses the [speech module](scenes/paper1_speech.py),
[Orpheus Q8](https://huggingface.co/unsloth/orpheus-3b-0.1-ft-GGUF),
[SNAC](https://huggingface.co/hubertsiuzdak/snac_24khz), CPU PyTorch,
SciPy, llama-cpp-python and faster-whisper. Fresh sampling changes timing.
Check pronunciation and pacing before accepting a replacement.

## Assemble the full film after section review

Use a separate output directory and combine the cached takes for all
sections. The narrator recomputes the global timeline. The paper PDF
comes from the revision shown above.

```bash
mkdir -p out/full
cp /vol/tts/selection-zac/* "$takes/"
cp /vol/tts/intro-probes/* "$takes/"
paper=ae472b1055d83c8e9d3dc1f6bd0b6af6ed68d0d6
git show "$paper:05_papers/paper1_muat/main.pdf" > out/manuscript.pdf
python selection/figure.py out/manuscript.pdf out/full/figure.png
python selection/narrate.py "$takes" --out out/full
bash selection/encode.sh "$PWD/out/full"
python selection/verify.py out/full
node selection/package.cjs out/full
python selection/sections.py out/full
```

The prior full MP4 and per-section players remain in
`out/selection-zac/` on the volume. The eight-section film with
the original grid is in `out/h_reworded/`.
