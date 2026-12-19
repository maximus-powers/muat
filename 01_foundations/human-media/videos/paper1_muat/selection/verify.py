"""Validate one completed review cut, including the streams in the MP4."""

import argparse
import json
from itertools import product
import math
import re
import subprocess
import wave
from pathlib import Path

from narrate import FPS, HERE, RATE, SECTIONS, read_script, script_for, stamp


def check(out: Path, section: int | None) -> None:
    script = (out / "SCRIPT.md").read_text()
    turns = json.loads((out / "turns.json").read_text())
    original = read_script(script_for(HERE / "SCRIPT.md", section), section)
    assert read_script(script, section) == original
    times = re.findall(r"(?m)^- \x60([0-9:.]+)\x60 ", script)
    cursor = 0.0
    for source, cue, time in zip(original, turns, times, strict=True):
        assert all(cue[key] == value for key, value in source.items())
        assert stamp(round(cursor * RATE), hours=False) == time == cue["time"]
        assert cursor == cue["start"] < cue["speech"] < cue["stop"] < cue["end"]
        cursor = cue["end"]
    with wave.open(str(out / "narration.wav")) as wav:
        assert wav.getnframes() / wav.getframerate() == cursor
    movie = str(out / "paper1.mp4")
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_chapters",
                "-of",
                "json",
                movie,
            ]
        )
    )
    streams = {s["codec_type"]: s for s in data["streams"]}
    video = streams["video"]
    assert (video["width"], video["height"]) == (1920, 1080)
    assert int(video["nb_frames"]) == round(cursor * FPS)
    for track in [video, streams["audio"]]:
        assert abs(float(track["duration"]) - cursor) < 0.001
    assert streams["subtitle"]["codec_name"] == "mov_text"
    starts = [cue for cue in turns if cue["id"].endswith(".01")]
    for cue, chapter in zip(starts, data["chapters"], strict=True):
        assert abs(float(chapter["start_time"]) - cue["start"]) < 0.001
        assert chapter["tags"]["title"] == f"{cue['chapter']}. {cue['title']}"
    text = " ".join(turn["text"] for turn in turns)
    if section in (None, 1):
        for role in ("subject model", "hypernetwork", "output model"):
            assert role in text.lower(), role
    assert not re.search(r"\b(?:first|second) (?:model|network)\b", text, re.IGNORECASE)
    assert [cue["chapter"] for cue in starts] == (
        [section] if section else list(SECTIONS)
    )
    embedded = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", movie, "-map", "0:s:0", "-f", "srt", "-"],
        text=True,
    )
    srt = (out / "paper1.srt").read_text()
    vtt = (out / "paper1.vtt").read_text()
    assert embedded.strip() == srt.strip()
    captions = vtt.strip().split("\n\n")[1:]
    words = []
    for cap in captions:
        timing, *lines = cap.splitlines()
        assert 1 <= len(lines) <= 2 and max(map(len, lines)) <= 40
        assert timing.replace(".", ",") in srt
        words.extend(lines)
    assert " ".join(words) == text
    print(
        f"{len(turns)} turns, {len(starts)} chapter{'s' if len(starts) != 1 else ''}, "
        f"{len(captions)} captions, "
        f"{video['nb_frames']} frames, {cursor:.3f} s of video and audio"
    )


def check_examples() -> None:
    for k in range(61):
        a = math.pi * k / 60
        assert math.isclose(math.cos(a) ** 2 + math.sin(a) ** 2, 1.0)
    # A sum of 100 coordinates divided by ten, with coordinate probes only.
    assert min(m for m in range(101) if math.sqrt((100 - m) / 100) <= 0.1) == 99

    # For three lines, check all orientations and compare with a single pair.
    def cost(angles: list[float]) -> float:
        return min(
            max(
                (1 - signs[i] * signs[j] * math.cos(u - v)) / 2
                for i, u in enumerate(angles)
                for j, v in enumerate(angles)
            )
            for signs in product((-1, 1), repeat=len(angles))
        )

    angles = [0.0, math.pi / 3, 2 * math.pi / 3]
    assert math.isclose(cost(angles[:2]), 0.25)
    assert math.isclose(cost(angles), 0.75)
    for i in range(31):
        values = [math.cos(i * math.pi / 31 - a) ** 2 for a in angles]
        assert math.isclose(sum(values) / len(values), 0.5)
    assert round(100 * (1 - 0.01) ** 100) == 37
    assert math.isclose((1 - 2 * 0.1) / 0.01, 80)
    assert 0.99**299 <= 0.05 < 0.99**298
    assert 0.01 - 2 * 0.005 == 0
    assert math.isclose((1 - 2 * 0.1) / (0.11 - 2 * 0.005), 8)
    for low, high, expected in [(1.8, 2, 0.38), (1.5, 1.5, 0.15)]:
        assert math.isclose((2 * high - 1.8 * low) / 2, expected)
    print("Circle, sizing, orientation, evaluation, probe and editing examples passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--section", type=int, choices=SECTIONS)
    args = parser.parse_args()
    check_examples()
    check(args.out, args.section)
