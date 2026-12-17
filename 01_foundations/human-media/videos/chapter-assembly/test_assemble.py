"""Exercise the timing contract and the mux with two short generated chapters."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from assemble import RATE, SAMPLES, assemble, captions, parse, stamp


def rows() -> list[dict[str, Any]]:
    return [
        dict(
            id="a",
            title="A #1",
            chapter=1,
            text="Left.",
            start=0,
            speech=0.1,
            stop=0.4,
            end=0.5,
        ),
        dict(
            id="b",
            title="B=2",
            chapter=2,
            text="Right.",
            start=0.5,
            speech=0.6,
            stop=0.9,
            end=1,
        ),
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"id": "a"},
        {"start": 0.501},
        {"start": 0.49},
        {"end": 0.999},
        {"text": " "},
        {"chapter": 3},
        {"title": ""},
        {"chapter": 1},
        {"speech": 0.4},
        {"stop": 1.1},
        {"stop": 0.6},
        {"speech": math.nan},
    ],
)
def test_invalid_edit(change: dict[str, Any]) -> None:
    edit = rows()
    edit[1].update(change)
    with pytest.raises(ValueError):
        parse(edit)


def test_empty_edit() -> None:
    with pytest.raises(ValueError, match="Empty"):
        parse([])


def test_caption_clocks() -> None:
    edit = parse(rows())
    assert captions(edit[1:]) == "WEBVTT\n\n00:00:00.100 --> 00:00:00.500\nRight.\n\n"
    assert "2\n00:00:00,600 --> 00:00:01,000\nRight." in captions(edit, srt=True)
    assert stamp(3600 * RATE - 1) == "01:00:00.000"


def test_bad_audio_length(tmp_path: Path) -> None:
    data = rows()
    (tmp_path / "turns.json").write_text(json.dumps(data))
    with wave.open(str(tmp_path / "s01.wav"), "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        output.writeframes(bytes(2 * (12 * SAMPLES - 1)))
    with pytest.raises(ValueError, match="length"):
        assemble(tmp_path, "Timing")


@pytest.mark.skipif(
    not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="requires FFmpeg"
)
def test_two_chapters(tmp_path: Path) -> None:
    (tmp_path / "turns.json").write_text(json.dumps(rows()))
    for number, color in enumerate(["red", "blue"], 1):
        part = tmp_path / f"s{number:02}"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={color}:size=1280x720:rate=24:duration=0.5",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                part.with_suffix(".mp4"),
            ],
            check=True,
        )
        with wave.open(str(part.with_suffix(".wav")), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            stream.writeframes(bytes([number, 0]) * (RATE // 2))
    assemble(tmp_path, "Timing")
    result = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_chapters",
                "-of",
                "json",
                tmp_path / "film.mp4",
            ]
        )
    )
    assert [c["tags"]["title"] for c in result["chapters"]] == ["A #1", "B=2"]
    assert [float(c["start_time"]) for c in result["chapters"]] == [0, 0.5]
    video, audio = result["streams"][:2]
    assert int(video["nb_frames"]) == 24
    assert audio["codec_name"] == "aac"
    assert float(audio["duration"]) == pytest.approx(1, abs=1 / RATE)
    with wave.open(str(tmp_path / "master.wav")) as master:
        master.setpos(RATE // 2 - 1)
        assert master.readframes(2) == bytes([1, 0, 2, 0])
    assert (tmp_path / "review/s02.jpg").stat().st_size > 0
    assert (tmp_path / "film.srt").is_file()
