"""Assemble frame-aligned chapters with one uninterrupted narration track."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import wave
from typing import Any
from dataclasses import dataclass
from pathlib import Path

FPS = 24
RATE = 48_000
SAMPLES = RATE // FPS


@dataclass(frozen=True)
class Cue:
    key: str
    title: str
    chapter: int
    text: str
    start: int
    speech: int
    stop: int
    end: int


def samples(seconds: float) -> int:
    if not math.isfinite(seconds):
        raise ValueError("Expected a finite timestamp")
    return round(seconds * RATE)


def parse(rows: list[dict[str, Any]]) -> list[Cue]:
    """Validate the continuous edit before encoding any media."""
    cues: list[Cue] = []
    seen: set[str] = set()
    for row in rows:
        cue = Cue(
            row["id"],
            row["title"],
            row["chapter"],
            row["text"],
            *(samples(row[k]) for k in ("start", "speech", "stop", "end")),
        )
        if not cue.key or cue.key in seen or not cue.text.strip():
            raise ValueError(f"Missing text or non-unique cue {cue.key}")
        seen.add(cue.key)
        if cue.start != (cues[-1].end if cues else 0):
            raise ValueError(f"Timeline gap or overlap at {cue.key}")
        if not (cue.start <= cue.speech < cue.stop <= cue.end):
            raise ValueError(f"Invalid speech interval at {cue.key}")
        if cue.end % SAMPLES:
            raise ValueError(f"Off-frame cut at {cue.key}")
        prior = cues[-1].chapter if cues else 0
        if cue.chapter < 1 or cue.chapter not in (prior, prior + 1):
            raise ValueError(f"Out-of-order chapter at {cue.key}")
        if not cue.title.strip() or (
            prior == cue.chapter and cues[-1].title != cue.title
        ):
            raise ValueError(f"Invalid chapter title at {cue.key}")
        cues.append(cue)
    if not cues:
        raise ValueError("Empty edit")
    return cues


def stamp(sample: int, srt: bool = False) -> str:
    seconds, ms = divmod(round(sample * 1000 / RATE), 1000)
    minutes, second = divmod(seconds, 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}:{second:02}{',' if srt else '.'}{ms:03}"


def split_line(text: str, limit: int = 78) -> list[str]:
    """Prefer sentence and clause endings when breaking a spoken line."""
    result: list[str] = []
    line = ""
    for word in text.split():
        if line and len(line) + len(word) + 1 > limit:
            result.append(line)
            line = ""
        line = (line + " " + word).strip()
        if len(line) >= limit // 2 and line[-1] in ".?!":
            result.append(line)
            line = ""
    if line:
        result.append(line)
    return result


def captions(cues: list[Cue], *, srt: bool = False) -> str:
    """Write a global SRT or chapter-local WebVTT from the same samples."""
    chunks = [] if srt else ["WEBVTT\n\n"]
    origin = 0 if srt else cues[0].start
    index = 0
    for cue in cues:
        lines = split_line(cue.text)
        total = sum(map(len, lines))
        used = 0
        start = cue.speech
        for i, line in enumerate(lines):
            used += len(line)
            end = cue.speech + round((cue.stop - cue.speech) * used / total)
            if i + 1 == len(lines):
                end = min(cue.end, end + round(0.25 * RATE))
            index += 1
            a, b = stamp(start - origin, srt), stamp(end - origin, srt)
            if a == b:
                raise ValueError(f"Caption too short at {cue.key}")
            prefix = f"{index}\n" if srt else ""
            chunks.append(f"{prefix}{a} --> {b}\n{line}\n\n")
            start = end
    return "".join(chunks)


def ffmpeg(*args: str | Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-y", *args], check=True
    )


def check_media(audio: Path, video: Path, expected: int) -> None:
    with wave.open(str(audio)) as wav:
        if wav.getparams()[:3] != (1, 2, RATE) or wav.getnframes() != expected:
            raise ValueError(f"Unexpected sample format or length in {audio}")
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames,avg_frame_rate,codec_name,width,height",
            "-of",
            "json",
            video,
        ]
    )
    v = json.loads(data)["streams"][0]
    if (v["codec_name"], v["width"], v["height"], v["avg_frame_rate"]) != (
        "h264",
        1280,
        720,
        f"{FPS}/1",
    ) or int(v["nb_frames"]) * SAMPLES != expected:
        raise ValueError(f"Unexpected video format or length in {video}")


def assemble(folder: Path, title: str) -> None:
    cues = parse(json.loads((folder / "turns.json").read_text()))
    review = folder / "review"
    review.mkdir(exist_ok=True)
    meta = [";FFMETADATA1", "title=" + escape(title)]
    video_list: list[str] = []
    with wave.open(str(folder / "master.wav"), "wb") as master:
        master.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for n in range(1, cues[-1].chapter + 1):
            part = [c for c in cues if c.chapter == n]
            start, end = part[0].start, part[-1].end
            name = f"s{n:02}"
            video = folder / f"{name}.mp4"
            audio = folder / f"{name}.wav"
            check_media(audio, video, end - start)
            with wave.open(str(audio)) as source:
                while block := source.readframes(RATE):
                    master.writeframesraw(block)
            if master.tell() != end:
                raise ValueError(f"Truncated narration in {audio}")
            meta.extend(
                [
                    "[CHAPTER]",
                    f"TIMEBASE=1/{RATE}",
                    f"START={start}",
                    f"END={end}",
                    "title=" + escape(part[0].title),
                ]
            )
            video_list.extend(
                [f"file '{video.name}'", f"duration {(end - start) / RATE:.10f}"]
            )
            (review / f"{name}.vtt").write_text(captions(part))
            poster = part[0].speech + (part[0].stop - part[0].speech) * 0.8
            ffmpeg(
                "-ss",
                f"{(poster - start) / RATE:.6f}",
                "-i",
                video,
                "-frames:v",
                "1",
                "-q:v",
                "2",
                review / f"{name}.jpg",
            )
    (folder / "film.srt").write_text(captions(cues, srt=True))
    (folder / "chapters").write_text("\n".join(meta) + "\n")
    (folder / "pictures").write_text("\n".join(video_list) + "\n")
    ffmpeg(
        "-i",
        folder / "master.wav",
        "-c:a",
        "aac",
        "-b:a",
        "72k",
        "-movie_timescale",
        str(RATE),
        folder / "narration.m4a",
    )
    ffmpeg(
        "-f",
        "concat",
        "-auto_convert",
        "0",
        "-i",
        folder / "pictures",
        "-i",
        folder / "narration.m4a",
        "-f",
        "ffmetadata",
        "-i",
        folder / "chapters",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c",
        "copy",
        "-map_chapters",
        "2",
        "-map_metadata",
        "2",
        "-movie_timescale",
        str(RATE),
        "-movflags",
        "+faststart",
        folder / "film.mp4",
    )
    print(f"{len(cues)} cues, {cues[-1].end // SAMPLES} frames, {stamp(cues[-1].end)}")


def escape(value: str) -> str:
    return re.sub(r"([\\=;#\n])", r"\\\1", value)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("title")
    args = cli.parse_args()
    assemble(args.directory, args.title)
