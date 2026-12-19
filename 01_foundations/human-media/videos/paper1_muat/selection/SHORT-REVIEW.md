# Short film and clip review

[Timed script](SHORT.md) · [Edit list](short.json)

The six sections follow the question from probes to a continuous choice of
weights, a test for universal approximation, and the cost of asking questions
during training. The 19 clips use 64 complete lines from the extended film.
A section in the short film can span more than one original chapter.

Open the generated `dist/index.html` locally. **Watch film** plays the
whole cut. Each row also plays independently. Select a clip number to link
to it. A fragment such as `#5.19` opens the corresponding drawing without
autoplay. A line omitted from this cut opens in the extended film.

Use **Notes** to comment on the clip. **Edit script** opens the lines at
their measured start times. Select a time to listen from that point. Clear
a line to suggest removing it. **Restore original script** discards only
that clip’s wording suggestions. Captions and audio always follow the
recording. Use **Copy feedback** or the download button to keep a Markdown
copy before switching browsers or files. Browser storage can be temporary
when viewing a local file or using a private window.

A revised opening has its own draft. If this browser holds notes or edits
for the previous opening, select **Download previous feedback** in Clip 01
to keep a JSON copy. The download includes the earlier wording. Changing
or restoring the current suggestions leaves that earlier draft intact.

## Build from a timed extended review

Run these commands from the video directory. Use Python 3.12 with NumPy,
FFmpeg with AAC and FLAC support, and Node with Playwright and Chromium.
Set `FFMPEG` or `CHROMIUM` to use an installed executable. No web server,
network access or GPU is needed.

```sh
node selection/test_drawing.cjs
python -B selection/test_short.py
python -B selection/short.py "$LONG_REVIEW" "$NEW_OUTPUT"
node selection/test_short.cjs "$NEW_OUTPUT"
```

`LONG_REVIEW` is the directory of an assembled extended review. Supply
the following files from the same build.

- `dist/` holds the self-contained animated player from `package.cjs`,
  the PDF, the fingerprint experiment, and the files they link to.
- `timing/full/turns.json` contains the 181 cues embedded in the player.
- `segments.json` records each source ID, kind, and integer sample positions
  for the beginning, speech, speech end and end of the block. The field
  names are `id`, `kind`, `start`, `speech`, `stop` and `end`. New
  recordings also carry the `key` from `narrate.take_id`.
- `report.json` supplies the recording counts and changes, sample count,
  sample rate, and checksums for the source, embedded audio, paper and
  experiment. The default build requires 157 original cues, 24 recorded
  additions or revisions, and no caption-only cues.

Use `--source` with the matching selection directory if it is separate
from the short film tools. The optional `--fixture` flag accepts an
interim review for testing only. A fixture carries a warning in the player
and in its timed script and uses separate browser storage.

The builder reads the decoded 24 kHz mono master once. It preserves all
speech and the silence on either side of each selected cue. It checks the
lossless FLAC against the selected samples before embedding it. Captions
follow the recorded phrase onsets in the opening. Elsewhere the player
estimates phrase timing from word counts within each speech interval. The player uses the original `film.draw`
for every shot. A Web Audio source plays the entire film continuously or
stops at the selected clip’s last sample. Use a browser with Web Audio
and FLAC decoding.

`NEW_OUTPUT` must be a new directory outside the master. It receives a
static `dist/` tree including an unchanged copy of the long review under
`extended/`, a sample timeline, an audio report and the measured
`SHORT.md`. The offline test writes `browser.json` there. Keep rendered
media, browser results and the static tree outside version control.
Refresh [the timed script](SHORT.md) from the completed recording whenever
the timing changes.
