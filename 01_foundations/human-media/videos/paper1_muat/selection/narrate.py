"""Build voice, cue sheet, captions and chapter markers from SCRIPT.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 24000
FPS = 24
STEP = RATE // FPS
GRID = "paper1_1_idea"
GRID_HASH = "ceefca77a956ffe0adea9d1db529ab4811bf0ff12586ee0f157cd2eefc010a98"
TIMING_HASH = "5e29dc3085d076383e4444290747deaf29cde0cbb01863325fed38fef9338482"
VOICE = "orpheus/zac"
# Written forms stay in the subtitles and transcript.
SAY = {
    "Borsuk–Ulam": "Bore sook Oo lam",
    "HyperDeepONet": "Hyper Deep Oh Net",
    "n coordinates": "en coordinates",
    "r squares": "ar squares",
    "power r.": "power ar.",
    "limit L.": "limit ell.",
    "over L ": "over ell ",
    "u and v.": "you and vee.",
    "’": "'",
    "Figure 1": "Figure one",
    "Yoneda": "Yo-neh-da",
}


def pronounce(text: str) -> str:
    for written, said in SAY.items():
        text = text.replace(written, said)
    return text


def take_id(text: str) -> str:
    return hashlib.sha256(f"{VOICE}-v1|{pronounce(text)}".encode()).hexdigest()[:20]


def read_script(script: str) -> list[dict[str, Any]]:
    turns = []
    chapter = index = 0
    title = ""
    for line in script.splitlines():
        if line.startswith("## "):
            number, title = line[3:].split(". ", 1)
            chapter, index = int(number), 0
        elif line.startswith("- "):
            index += 1
            _, text = line.rsplit(chr(96) + " ", 1)
            turns.append(
                {
                    "chapter": chapter,
                    "title": title,
                    "id": f"{chapter}.{index:02}",
                    "text": text,
                }
            )
        elif chapter and line.strip():
            raise ValueError(f"Unrecognized script line {line!r}")
    if [sum(t["chapter"] == i for t in turns) for i in range(1, 10)] != [
        26,
        8,
        15,
        11,
        11,
        9,
        11,
        5,
        3,
    ] or len(turns) != 99:
        raise ValueError("Update scene cues when adding or removing turns")
    return turns


def stamp(samples: int, *, hours: bool = True) -> str:
    minutes, rest = divmod(round(samples * 1000 / RATE), 60000)
    prefix = f"{minutes // 60:02}:" if hours else ""
    return f"{prefix}{minutes % 60:02}:{rest // 1000:02}.{rest % 1000:03}"


def chunks(text: str) -> list[str]:
    """Prefer punctuation. Keep captions to at most two lines of 40 characters."""
    phrases = []
    while len(text) > 72:
        n = max(
            (i + 1 for i, c in enumerate(text[:70]) if c in ".,?!" and i >= 37),
            default=0,
        )
        if not n:
            n = text.rfind(" ", 0, 65)
        if len(text) - n < 20:
            n = text.rfind(" ", 0, len(text) // 2 + 3)
        if n <= 0:
            raise ValueError("Caption needs a space or punctuation")
        phrases.append(text[:n])
        text = text[n:].strip()
    phrases.append(text)
    for i, p in enumerate(phrases):
        if len(p) > 40:
            spaces = (j for j, c in enumerate(p) if c == " ")
            j = min(spaces, key=lambda n: abs(2 * n - len(p)))
            phrases[i] = p[:j] + "\n" + p[j + 1 :]
    return phrases


def read_audio(path: Path) -> np.ndarray:
    with wave.open(str(path)) as take:
        if (take.getframerate(), take.getsampwidth(), take.getnchannels()) != (
            RATE,
            2,
            1,
        ):
            raise ValueError(f"Expected mono 24 kHz 16-bit PCM in {path}")
        return np.frombuffer(take.readframes(take.getnframes()), dtype="<i2")


def record(archive: Path, takes: Path, out: Path, source: Path) -> None:
    script = source.read_text()
    turns = read_script(script)
    out.mkdir(exist_ok=True, parents=True)
    files = [archive / f"{GRID}.{ext}" for ext in ("mp4", "json")]
    for path, digest in zip(files, (GRID_HASH, TIMING_HASH), strict=True):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected opening asset {path}")
    cues = json.loads(files[1].read_text())["cues"]
    if [turn["text"] for turn in turns[:4]] != [cue["text"] for cue in cues[:4]]:
        raise ValueError("The four original grid lines must match the source clip")
    # Preserve the original sound, pauses and pictures until the fourth square opens.
    frames = round(cues[4]["t"] * FPS)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-i",
            str(files[0]),
            "-t",
            str(frames / FPS),
            "-ac",
            "1",
            "-ar",
            str(RATE),
            str(out / "grid.wav"),
            "-ss",
            str(cues[4]["t"] - 0.4),
            "-frames:v",
            "1",
            str(out / "grid.png"),
        ],
        check=True,
    )
    intro = read_audio(out / "grid.wav")
    (out / "intro.txt").write_text(str(frames))
    cursor = 0
    meta = [";FFMETADATA1", "title=From Observations to Weights"]
    vtt = ["WEBVTT\n"]
    srt: list[str] = []
    with wave.open(str(out / "narration.wav"), "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for i, turn in enumerate(turns):
            key = take_id(turn["text"])
            if i < 4:
                cue = cues[i]
                start = max(cursor + 1, round(cue["t"] * RATE))
                end = round((cue["t"] + cue["dur"]) * RATE)
                boundary = round(cues[i + 1]["t"] * FPS) * STEP
                if not start < end < boundary or len(intro) < boundary:
                    raise ValueError("Invalid archival timing")
                samples = intro[start:end]
                audio.writeframes(intro[cursor:boundary].tobytes())
                tail = boundary - end
            else:
                samples = read_audio(takes / f"{key}.wav")
                lead = 12 * STEP if turn["id"].endswith(".01") else STEP
                last = i + 1 == len(turns) or turns[i + 1]["chapter"] != turn["chapter"]
                tail = (45 if i + 1 == len(turns) else 20 if last else 9) * STEP
                tail += (-len(samples)) % STEP
                start = cursor + lead
                end = start + len(samples)
                audio.writeframes(b"\0" * (2 * lead))
                audio.writeframes(samples.tobytes())
                audio.writeframes(b"\0" * (2 * tail))
            turn.update(
                start=cursor / RATE,
                speech=start / RATE,
                stop=end / RATE,
                end=(end + tail) / RATE,
                time=stamp(cursor, hours=False),
            )
            words = 0
            n_words = len(turn["text"].split())
            for phrase in chunks(turn["text"]):
                a = start + round(len(samples) * words / n_words)
                words += len(phrase.split())
                b = start + round(len(samples) * words / n_words)
                line = f"{stamp(a)} --> {stamp(b)}"
                vtt.append(f"{line}\n{phrase}\n")
                srt.append(f"{len(srt) + 1}\n{line.replace('.', ',')}\n{phrase}\n")
            cursor = end + tail
    for t in turns:
        if t["id"].endswith(".01"):
            meta += [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={round(1000 * t['start'])}",
                f"END={round(1000 * max(x['end'] for x in turns if x['chapter'] == t['chapter']))}",
                f"title={t['chapter']}. {t['title']}",
            ]
    times = iter(t["time"] for t in turns)
    timed = re.sub(r"(?m)(?<=^- \x60)\d+:\d+\.\d+", lambda _: next(times), script)
    (out / "SCRIPT.md").write_text(timed)
    (out / "turns.json").write_text(json.dumps(turns, indent=2, ensure_ascii=False))
    (out / "chapters.txt").write_text("\n".join(meta) + "\n")
    (out / "paper1.vtt").write_text("\n".join(vtt))
    (out / "paper1.srt").write_text("\n".join(srt))
    print(stamp(cursor))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("takes", type=Path)
    parser.add_argument("--out", type=Path, default=HERE.parent / "out")
    parser.add_argument("--script", type=Path, default=HERE / "SCRIPT.md")
    args = parser.parse_args()
    record(args.archive, args.takes, args.out, args.script)
