# From Observations to Weights

*A Meta Universal Approximation Theorem* · [Paper 1](https://github.com/maximus-powers/muat/blob/01af34c8daac80251c586d98ab74377e76d3f3ce/05_papers/paper1_muat/main.pdf) · [Fingerprint experiment](selection/fingerprint.html)

How many questions would you have to ask a neural network before you
could build a copy with the exact same behavior? Can networks be fingerprinted,
merged and edited across modalities and architectures?

| Cut | Recorded runtime | Contents |
| --- | --- | --- |
| [Short film](selection/SHORT.md) | 09:00.375 | 6 sections, 19 clips, 64 cues |
| [Extended film](selection/SCRIPT.md) | 26:08.917 | 12 chapters, 181 cues |

Both cuts use the original Orpheus **Zac** voice. The extended film reuses
157 original recordings and 18 additions to chapters 5 and 6.
Six new recordings cover the opening clip. The short film keeps each selected
cue intact. Cue IDs stay the same across cuts. The times in each script
follow its own audio.

## Review a clip

Open the built `dist/index.html` and choose **Watch film** or play one row.
Each row has its own player, **Notes** and **Edit script**. Select a time
to hear the line. Change its wording or clear it to suggest a cut.
**Restore original script** resets that clip’s suggestions and keeps its
notes. Edits leave the recording and captions unchanged.

Use **Copy feedback** or download the Markdown before switching browsers
or devices. Feedback stays in the browser. The extended player keeps its
own section notes and edits. Use **Save edits** there to export them.

| Start in short film | Start in extended film | Cue | What to look for |
| --- | --- | --- | --- |
| 00:32.458 | 00:32.458 | 1.06 | The question behind the theorem |
| 05:30.083 | 11:53.333 | 5.11 | How two readings determine three output weights |
| 06:50.917 | 13:14.167 | 5.19 | Text and audio models on the same axes, with illustrative scores |
| 07:11.833 | 15:30.583 | 6.15 | Six questions in sequence, 63 in advance or nine in three rounds |
| 07:52.958 | 16:11.708 | 6.19 | Evaluating and regenerating one block at a time |

## Rebuild the short film

Run from this directory with Python 3.12, NumPy, Node, FFmpeg with AAC
and FLAC support, and Playwright with Chromium. Set `LONG_REVIEW` to the
[complete extended review](selection/SHORT-REVIEW.md#build-from-a-timed-extended-review)
with its timing, segment list, audio report and player files. Use a new
output directory. Recordings, rendered players and build reports stay
outside Git.

```sh
python -B selection/test_sections.py
node selection/test_drawing.cjs
python -B selection/test_short.py
python -B selection/short.py "$LONG_REVIEW" out/short
node selection/test_short.cjs out/short
cmp selection/SHORT.md out/short/SHORT.md
```

To change a clip, edit the ordered cue IDs in [the clip list](selection/short.json).
Keep each cue whole. If the structure changes, update the counts in the
builder and tests. Rebuild and review the new timed script before replacing
`selection/SHORT.md`. The comparison above checks the current cut.

## Revise one chapter or the full narration

Edit the wording in [the extended script](selection/SCRIPT.md). For added
or removed lines, update `TURN_COUNTS` in [narrate.py](selection/narrate.py),
the corresponding shots in [intro.js](selection/intro.js) or
[drawing.js](selection/drawing.js), and any affected clip IDs.

Set `TAKES` to the directory of mono 24 kHz, 16-bit WAV files named by
`narrate.take_id`. [record.py](selection/record.py) can record missing
lines with the Zac preset. Set `PAPER_PDF` to the absolute path of the
linked PDF. Extracting Figure 1 requires Pillow and PyMuPDF 1.26.6.

```sh
PREVIEW_ONLY=1 bash selection/section.sh 5 "$TAKES" out/sections
mkdir -p out/full
python -B selection/figure.py "$PAPER_PDF" out/full/figure.png
python -B selection/narrate.py "$TAKES" --out out/full
ffmpeg -i out/full/narration.wav -c:a aac -b:a 72k -ar 24000 -ac 1 -movie_timescale 24000 out/full/voice.m4a
node selection/package.cjs out/full --animated
```

The chapter preview starts at zero. Open `out/full/animation.html` for
the full preview. These commands compute new timings from individual
takes. The recorded cut preserves the original pauses after cues 5.10
and 6.14. Use the complete timed review above to reproduce that edit.
