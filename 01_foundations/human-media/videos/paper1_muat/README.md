# From Observations to Weights

*A Meta Universal Approximation Theorem* · MUAT Paper 1

[Narration](selection/SCRIPT.md) · [Fingerprint experiment](selection/fingerprint.html) · [Manuscript](https://github.com/maximus-powers/muat/blob/5ae7c6e1d6801d6e7319b7c945e096333144a80f/05_papers/paper1_muat/main.pdf) · [Previous introduction](https://github.com/maximus-powers/muat/tree/1eece8f0c645e7ed4624760d2710900d8cd772b9/01_foundations/human-media/videos/paper1_muat) · [Manim source](MANIM.md)

How many questions would you have to ask a neural network before you
could build a working copy? Could editing it take fewer questions?

Follow one input through a function and then through a network. On the
other side of the grid, follow a probe to its answer. The identity probe
explains why the top loop closes exactly. The lower loop asks how close
we can come with just two probes and a hypernetwork that writes weights.

The same line and its two possible directions reappear in Sections 1, 5,
7 and 8. The film returns to the grid in Section 10 with a new request.
Both edits save a measurement. Only one lowers the worst error.

## Recording status

The first-person script has 179 cues across 12 sections. Recording with
the original Orpheus **Zac** voice is in progress. The new running time
and chapter starts will come from the recordings. Each section still
builds independently with a clock starting at zero.

I revised 18 lines and added 16 at the ends of Sections 5 and 6. Earlier
cue IDs and source timestamps stay in place. The times on 5.11–5.18 and
6.15–6.22 are unique editing placeholders. The build replaces every
timestamp with a time measured from the audio.

Open [the standalone experiment](selection/fingerprint.html) in a browser
to change the two heights, rescale the three ReLUs or add a third probe.
The decoder is constructed by hand. Section 6 compares six sequential
questions, 63 questions planned in advance and nine in three rounds.
It then follows one block through evaluation and gradient replay.

## Review by section · 14 December 2026

The [previous recorded cut](https://github.com/maximus-powers/muat/tree/6823af50fa9fdb132c854de9d928c672406cb044/01_foundations/human-media/videos/paper1_muat)
runs 23m 10s. The table and the introduction pause point below refer to
that cut. Chapter starts are rounded to the nearest second.

In Section 1 choose **Theorem** for the proposal, **Figure 1** for the
grid or **Both routes** to compare the two loops. To try the argument
yourself, pause at 01:56 with the fourth cell still empty. What takes
the place of the object? Which arrow specifies the desired behavior?
What would count as agreement between the two routes?

| Start | Section | Question to review |
| --- | --- | --- |
| 00:00 | 1. When can one network generate another? | Does the grid explain the question behind the half-turn? |
| 05:06 | 2. Three errors for one task | Which constraint raises the error? |
| 06:19 | 3. The finite mixture criterion | Why do finite lists suffice, and what does the sharp penalty compare? |
| 09:02 | 4. When two tasks settle the question | What probe separation survives measurement noise? |
| 10:28 | 5. When continuous weights cost nothing | When can we blend weights safely? |
| 11:57 | 6. How many probes and weights? | Why might one code coordinate require 99 probes? |
| 13:52 | 7. The exact cost of mixing squares | Why can three lines cost more than any pair alone? |
| 15:49 | 8. The cost of generating a factor | How does the number of squared responses change the best error? |
| 18:00 | 9. What an average can hide | Why can 100 random tests miss every failure, and when do 299 suffice? |
| 19:41 | 10. A probe needed for copying can be discarded for editing | Which part of the answer does the edit supply? |
| 21:27 | 11. Relation to earlier work and scope | Which conclusions use earlier results? |
| 22:29 | 12. What a guarantee requires | What can we decide before training? |

Section 3 compares infima. A single architecture must handle all mixtures
of a given list at a given tolerance. The family may supply another
architecture at a different tolerance. The film sketches arguments and
examples. The manuscript gives the complete hypotheses and proofs.

Open `animation.html` for the smaller review copy or `paper1_review.html`
for the 1080p MP4 with captions. Tap a timestamp to play a line.
Editing pauses the narration. Clear a line to suggest a cut or choose
**Restore** to undo it. Add section comments under **Notes**.

The browser keeps edits and section notes separately for each timed
script. Keep the earlier player and use **Save edits** there before
switching cuts. Open the same copy to return to its notes.
Use **Copy feedback for chat** and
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

The private `paper1-film` volume holds the 14 December reference takes in
`tts/probes-95d5d59/takes.tar`. Extract into a writable directory.
Each file is keyed by voice and pronunciation. An unchanged line reuses
its existing audio. During review, `PREVIEW_ONLY=1` plays the drawings
against the section audio and skips the MP4 render.

```bash
section=1
takes="$PWD/out/takes"
mkdir -p "$takes"
tar -xf /vol/tts/probes-95d5d59/takes.tar -C "$takes"
paper=5ae7c6e1d6801d6e7319b7c945e096333144a80f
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
node selection/test_drawing.cjs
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

## Earlier cuts · 14 December 2026

The private volume stores the 23m 10s animated review in
`out/probes-95d5d59/full/`, the individual players under
`out/probes-95d5d59/chaps/` and the captioned introduction in
`out/probes-95d5d59/chaps/01/paper1.mp4`.
The earlier Section 1 review is under `out/intro-four-corners/`.
The previous twelve-section review is under `out/mixtures-435f449/`.
The prior full MP4 and per-section players remain in
`out/selection-zac/` on the volume. The eight-section film with
the original grid is in `out/h_reworded/`.
