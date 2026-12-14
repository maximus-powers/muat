# From Observations to Weights

*The Cost of Continuous Weight Selection* · MUAT Paper 1

[Timed script](selection/SCRIPT.md) · [Manuscript](https://github.com/maximus-powers/muat/blob/ae472b1055d83c8e9d3dc1f6bd0b6af6ed68d0d6/05_papers/paper1_muat/main.pdf) · [Earlier Manim source](MANIM.md)

Why is the lower-right corner of the grid empty? Follow a function down
to its neural approximation and across to the Yoneda lemma. The fourth
cell asks what happens when a hypernetwork reads a few responses from a
subject model and writes the weights of an output model. A line rotating
through half a turn shows why even complete information can fall short.

The opening uses the first four recordings and animation from the earlier
eight-section review. The lower-right cell, half-turn argument and remaining
sections follow the revised paper. The voice is Orpheus **Zac** throughout.
Section 1 uses “hypernetwork” for the paper's decoder in this neural example.
Section 2 shows Figure 1 from the paper, including its original notation.

| Start | Section | Question |
| --- | --- | --- |
| 00:00 | 1 | Can knowing every answer still leave the weights out of reach? |
| 04:35 | 2 | Which errors come from observation, representation and continuous selection? |
| 05:45 | 3 | How many rows does the output model need? |
| 07:52 | 4 | How can a hundred tests miss the worst error? |
| 09:20 | 5 | Which probe makes a given tolerance attainable? |
| 10:44 | 6 | When can we blend weights without extra error? |
| 11:58 | 7 | Why can an edit need fewer probes than a copy? |
| 13:26 | 8 | Which conclusions follow from earlier work? |
| 14:13 | 9 | What should we change before training? |

## Review a section

The private review bundle includes a full MP4, a single-file player with
an editable script, and numbered folders under `sections/`. Open a section's
`paper1_review.html` for its own video, relative timestamps and notes. The
full-length player uses the time from the beginning of the entire film.

Tap a line's time to play it. Editing pauses the video and shows the
recorded wording. Clear the line to propose a cut or use **Restore** to
undo it. Add comments under **Notes**. **Copy feedback** and **Save edits**
include the original lines and times. **Save script** exports the edited
text. Export changes before switching devices. Autosave is local to the
browser and may be disabled in a private or embedded viewer.

## Rebuild from the archived opening and approved takes

The source for the eight-section edition is commit `bc28703`. The original
section video and its cue sheet are in the private Modal volume
`paper1-film`, under `out/h_reworded/`. The renderer verifies both files'
SHA-256 digests and checks that the four opening lines match. The newer
takes are 24 kHz mono 16-bit WAV files keyed by the voice and pronunciation.
Reuse the saved takes to reproduce this cut. Fresh sampling changes the
pace and requires a new review.

In this directory use Python 3.12, Node 20, FFmpeg with libx264 and libopus,
Lato, Nimbus Roman and DejaVu Sans. Mount the volume at `/vol` and keep
models and renders outside Git. Fetch the manuscript revision first in a
shallow clone.

```bash
mkdir -p out/node
export NODE_PATH="$PWD/out/node/node_modules"
npm install --prefix out/node --no-audit --no-fund @resvg/resvg-js@2.6.2 puppeteer-core@24.19.0
python -m pip install numpy pillow pymupdf==1.26.6
paper=ae472b1055d83c8e9d3dc1f6bd0b6af6ed68d0d6
git show "$paper:05_papers/paper1_muat/main.pdf" > out/manuscript.pdf
python selection/figure.py out/manuscript.pdf out/figure.png
archive=/vol/out/h_reworded
python selection/narrate.py "$archive" /vol/tts/selection-zac --out out
cp out/SCRIPT.md selection/SCRIPT.md
bash selection/encode.sh "$PWD/out" "$archive"
python selection/verify.py out
node selection/package.cjs out
python selection/sections.py out
```

For a changed script, use an editable copy of the takes and run
`python selection/record.py /path/to/orpheus-3b-0.1-ft-Q8_0.gguf /path/to/takes`
before narrating. The optional recorder uses the [earlier speech module](scenes/paper1_speech.py),
[Orpheus Q8](https://huggingface.co/unsloth/orpheus-3b-0.1-ft-GGUF),
[SNAC](https://huggingface.co/hubertsiuzdak/snac_24khz), CPU PyTorch,
SciPy, llama-cpp-python and faster-whisper. The reviewed takes were sampled
in batches and checked against Whisper. This single-line recorder uses
the same preset and selects from multiple readings. Inspect both sound and
transcripts before accepting a replacement. Keep the four original lines
paired with their source video. For added or removed turns, update the cue
indices in the renderer and the counts in the parser and player tests.

## Smaller players and verification

```bash
ffmpeg -v error -y -i out/narration.wav -c:a libopus -b:a 22k -vbr on -application voip -ac 1 -ar 24000 out/voice.ogg
ffmpeg -v error -y -i "$archive/paper1_1_idea.mp4" -t 118.208333 -an -vf 'fps=15,scale=864:486:flags=lanczos' -c:v libx264 -crf 23 -g 45 -preset veryfast -movflags +faststart out/opening.mp4
ffmpeg -v error -y -i out/grid.png -vf scale=1120:-2 -frames:v 1 -q:v 3 out/grid.jpg
node selection/package.cjs out --animated
ffmpeg -v error -y -i out/paper1.mp4 -map 0:v:0 -map 0:a:0 -vf 'scale=854:480:flags=lanczos,setsar=1' -c:v libx264 -crf 23 -preset veryfast -g 48 -c:a aac -b:a 48k -ac 1 -movflags +faststart out/mobile.mp4
node selection/package.cjs out --compact
export CHROMIUM=/usr/bin/chromium-headless-shell
node selection/test_review.cjs out/animation.html
node selection/test_review.cjs out/paper1_review.html
node selection/test_review.cjs out/inline.html
```

The smallest player synchronizes the archived grid clip to the narration,
then draws the remaining scenes from the MP4 renderer's SVG functions.
The MP4 editions include selectable English captions. The original Manim
renders and the earlier review copies remain separate.
