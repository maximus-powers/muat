"""Package a video and editable transcript for each paper section."""

import argparse
import json
import subprocess
from itertools import groupby
from pathlib import Path
from typing import Any

from narrate import FPS, HERE, RATE, chunks, stamp


def keyframes(movie: Path) -> set[int]:
    """Return exact access points on the film's 24 Hz timeline."""
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,flags",
            "-of",
            "csv=p=0",
            str(movie),
        ],
        text=True,
    )
    return {
        round(float(pts) * FPS)
        for pts, flags in (
            row.split(",", 1) for row in output.splitlines() if "," in row
        )
        if flags.startswith("K")
    }


def write_chapter(
    out: Path, number: int, turns: list[dict[str, Any]], access: set[int]
) -> None:
    start = turns[0]["start"]
    duration = turns[-1]["end"] - start
    frames = round(duration * FPS)
    dest = out / "sections" / f"{number:02}"
    dest.mkdir(parents=True, exist_ok=True)
    captions = ["WEBVTT\n"]
    lines = [f"## {number}. {turns[0]['title']}\n"]
    for turn in turns:
        for field in ("start", "speech", "stop", "end"):
            turn[field] = round((turn[field] - start) * RATE) / RATE
        turn["time"] = stamp(round(turn["start"] * RATE), hours=False)
        lines.append("- \x60" + turn["time"] + "\x60 " + turn["text"])
        count = 0
        length = len(turn["text"].split())
        begin = round(turn["speech"] * RATE)
        span = round(turn["stop"] * RATE) - begin
        a = begin
        for phrase in chunks(turn["text"]):
            count += len(phrase.split())
            b = begin + round(span * count / length)
            captions.append(f"{stamp(a)} --> {stamp(b)}\n{phrase}\n")
            a = b
    (dest / "turns.json").write_text(json.dumps(turns, ensure_ascii=False))
    (dest / "SCRIPT.md").write_text("\n".join(lines) + "\n")
    (dest / "paper1.vtt").write_text("\n".join(captions))
    # Older masters can have a keyframe one frame late. Decode accurately
    # only for affected chapters. Always slice the original PCM for audio.
    video_args = ["-c:v", "copy", "-frames:v", str(frames)]
    if round(start * FPS) not in access:
        print(f"Decoding section {number} for a frame-accurate cut", flush=True)
        video_args = [
            "-t",
            str(duration),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads:v",
            "4",
            "-crf",
            "17",
        ]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            str(start),
            "-i",
            str(out / "paper1.mp4"),
            "-ss",
            str(start),
            "-t",
            str(duration),
            "-i",
            str(out / "narration.wav"),
            "-i",
            str(dest / "paper1.vtt"),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:s:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            *video_args,
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-ar",
            "48000",
            "-af",
            "volume=0.97",
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=eng",
            "-disposition:s:0",
            "0",
            "-movflags",
            "+faststart",
            str(dest / "paper1.mp4"),
        ],
        check=True,
    )
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                str(dest / "paper1.mp4"),
            ]
        )
    )
    video, audio, captions_info = data["streams"]
    if (
        int(video["nb_frames"]) != frames
        or abs(float(video["duration"]) - duration) > 0.001
    ):
        raise ValueError(f"Video timing mismatch in section {number}")
    if (
        abs(float(audio["duration"]) - duration) > 0.11
        or captions_info["codec_name"] != "mov_text"
    ):
        raise ValueError(f"Audio or caption mismatch in section {number}")
    subprocess.run(["node", str(HERE / "package.cjs"), str(dest)], check=True)
    print(
        f"{number}. {turns[0]['title']}   {duration:.3f}s   {len(turns)} lines",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    root = parser.parse_args().out
    all_turns = json.loads((root / "turns.json").read_text())
    access = keyframes(root / "paper1.mp4")
    for chapter, segment in groupby(all_turns, key=lambda t: t["chapter"]):
        write_chapter(root, chapter, list(segment), access)
