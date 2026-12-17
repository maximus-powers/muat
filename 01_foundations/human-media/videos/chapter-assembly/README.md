# Assemble narrated chapters

Use this tool when each chapter has a silent 1280 × 720 H.264 video at 24 fps and a mono, 16-bit PCM WAV at 48 kHz. Use the same H.264 encoder settings for each chapter. It joins the samples before encoding AAC once, so encoder delay does not accumulate at cuts. FFmpeg and ffprobe must be on the path. Run with Python 3.10 or later.

Use a working directory outside the checkout for the media. Number the input pairs `s01.mp4`, `s01.wav`, then `s02.mp4`, `s02.wav` and so on. In the same directory, list the cues in `turns.json`. For a single two-second chapter, the file could contain

```json
[
  {
    "id": "point",
    "chapter": 1,
    "title": "Drawing a line",
    "start": 0,
    "speech": 0.25,
    "stop": 1.75,
    "end": 2,
    "text": "Mark the first point."
  }
]
```

Times are in seconds from the start of the full film. Each cue covers a whole number of frames, including its pauses. The next cue starts exactly where this one ends. Speech can start or stop inside a frame. Longer captions share the speech interval in proportion to line length. Review their pacing against the recording.

From this directory, run

```sh
python assemble.py /path/to/media "Drawing"
python -m pytest -q test_assemble.py
```

The command writes `film.mp4` with chapter marks, `film.srt` for the full timeline, and chapter-local captions and posters under `review/`. It also writes `master.wav`, `narration.m4a`, `chapters` and `pictures` for inspection. Rerunning replaces these outputs. The test suite generates its own short media fixture with libx264.
