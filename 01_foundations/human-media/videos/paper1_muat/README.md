# From Observations to Weights

*A Meta Universal Approximation Theorem* · MUAT Paper 1

[Timed script](selection/SCRIPT.md) · [Manuscript](https://github.com/maximus-powers/muat/blob/435f449361ee00db5235e3a883bc1c3b3d2ed4db/05_papers/paper1_muat/main.pdf) · [Previous introduction](https://github.com/maximus-powers/muat/tree/1eece8f0c645e7ed4624760d2710900d8cd772b9/01_foundations/human-media/videos/paper1_muat) · [Manim source](MANIM.md)

How many questions would you have to ask a neural network before you
could build a working copy? Could editing it take fewer questions?

The opening grid connects universal approximation with the Yoneda lemma.
A hypernetwork reads the subject model’s responses and writes the weights
of the output model. The half-turn shows how this can fail even with
perfect readings. Section 3 asks what an output architecture must allow
for the readings to be the only limit. Sections 6 and 7 compute the cost
of two particular constraints.

## Review by section

The twelve chapters follow the paper in order. Orpheus **Zac** narrates
the film. Times below follow the revised script, rounded to the nearest
second. Only Section 1 has been rendered with the new introduction.
The previous full cut runs 20m 44s.

In the standalone introduction, choose **Theorem** for the proposal,
**Figure 1** for the grid or **Both routes** to replay both diagrams together.
The Yoneda correspondence is exact. In the two-probe example the
comparison is between the requested and generated behaviors.

| Start | Section | Question to review |
| --- | --- | --- |
| 00:00 | 1. When can one network generate another? | Does the grid explain the question behind the half-turn? |
| 04:22 | 2. Three errors for one task | Which constraint raises the error? |
| 05:32 | 3. The finite mixture criterion | Why do finite lists suffice, and what does the sharp penalty compare? |
| 07:57 | 4. When two tasks settle the question | What probe separation survives measurement noise? |
| 09:22 | 5. When continuous weights cost nothing | When can we blend weights safely? |
| 10:46 | 6. How many probes and weights? | Why might one code coordinate require 99 probes? |
| 12:30 | 7. The exact cost of mixing squares | Why can three lines cost more than any pair alone? |
| 14:15 | 8. The cost of generating a factor | How does the number of squared responses change the best error? |
| 16:23 | 9. What an average can hide | How can a hundred tests miss the entire failure region? |
| 17:51 | 10. A probe needed for copying can be discarded for editing | Which part of the answer does the edit supply? |
| 19:20 | 11. Relation to earlier work and scope | Which conclusions use earlier results? |
| 20:16 | 12. What a guarantee requires | What can we decide before training? |

Section 3 compares infima. A single architecture must handle all mixtures
of a given list at a given tolerance. The family may supply another
architecture at a different tolerance. The film sketches arguments and
examples. The manuscript gives the complete hypotheses and proofs.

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

The private `paper1-film` volume holds the recordings for this cut in
`tts/intro-four-corners/takes.tar`. Extract into a writable directory.
Each file is keyed by voice and pronunciation. An unchanged line reuses
its existing audio. During review, `PREVIEW_ONLY=1` plays the drawings
against the section audio and skips the MP4 render.

```bash
section=1
takes="$PWD/out/takes"
mkdir -p "$takes"
tar -xf /vol/tts/intro-four-corners/takes.tar -C "$takes"
paper=435f449361ee00db5235e3a883bc1c3b3d2ed4db
git show "$paper:05_papers/paper1_muat/main.pdf" > out/manuscript.pdf
export PAPER_PDF="$PWD/out/manuscript.pdf"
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
python selection/figure.py "$PAPER_PDF" out/full/figure.png
python selection/narrate.py "$takes" --out out/full
ffmpeg -y -i out/full/narration.wav -c:a aac -b:a 54k -ar 24000 -ac 1 -movflags +faststart out/full/voice.m4a
node selection/package.cjs out/full --animated
node selection/test_review.cjs out/full/animation.html
bash selection/encode.sh "$PWD/out/full"
python selection/verify.py out/full
node selection/package.cjs out/full
python selection/sections.py out/full
```

The private Section 1 review is under `out/intro-four-corners/`.
The previous twelve-section review is under `out/mixtures-435f449/`.
The prior full MP4 and per-section players remain in
`out/selection-zac/` on the volume. The eight-section film with
the original grid is in `out/h_reworded/`.
