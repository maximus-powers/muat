"""Build voice, cue sheet, captions and chapter markers from SCRIPT.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 24000
FPS = 24
STEP = RATE // FPS
VOICE = "am_michael"
SPEED = 0.97
MODEL = {
    "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
# Pronunciation only. Captions and the editable script keep the written forms.
SAY = {
    "Borsuk–Ulam": "Bore sook Oo lam",
    "HyperDeepONet": "Hyper Deep Oh Net",
    "n coordinates": "en coordinates",
    "r squares": "ar squares",
    "power r.": "power ar.",
    "limit L.": "limit ell.",
    "over L ": "over ell ",
    "u and v.": "you and vee.",
}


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
                dict(
                    chapter=chapter, title=title, id=f"{chapter}.{index:02}", text=text
                )
            )
        elif chapter and line.strip():
            raise ValueError(f"Unrecognized script line {line!r}")
    if [sum(t["chapter"] == i for t in turns) for i in range(1, 10)] != [
        15,
        8,
        15,
        11,
        11,
        9,
        11,
        5,
        3,
    ] or len(turns) != 88:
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


def record(models: Path, out: Path, source: Path) -> None:
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    script = source.read_text()
    turns = read_script(script)
    for name, checksum in MODEL.items():
        with (models / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != checksum:
                raise ValueError(f"Unexpected model checksum for {name}")
    session = ort.SessionOptions()
    session.intra_op_num_threads = 2
    session.inter_op_num_threads = 1
    engine = Kokoro.from_session(
        ort.InferenceSession(
            str(models / "kokoro-v1.0.onnx"),
            sess_options=session,
            providers=["CPUExecutionProvider"],
        ),
        str(models / "voices-v1.0.bin"),
    )
    cache = out / "takes"
    cache.mkdir(parents=True, exist_ok=True)
    cursor = 0
    meta = [";FFMETADATA1", "title=From Observations to Weights"]
    vtt = ["WEBVTT\n"]
    srt: list[str] = []
    with wave.open(str(out / "narration.wav"), "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for i, turn in enumerate(turns):
            spoken = turn["text"]
            for written, pronunciation in SAY.items():
                spoken = spoken.replace(written, pronunciation)
            key = hashlib.sha256(f"{VOICE}-{SPEED}-{spoken}".encode()).hexdigest()[:24]
            take = cache / f"{key}.npy"
            if not take.exists():
                samples, rate = engine.create(
                    spoken, voice=VOICE, speed=SPEED, lang="en-us"
                )
                if rate != RATE:
                    raise ValueError(rate)
                np.save(take, samples)
            samples = np.load(take)
            lead = 12 * STEP if turn["id"].endswith(".01") else STEP
            last = i + 1 == len(turns) or turns[i + 1]["chapter"] != turn["chapter"]
            tail = (45 if i + 1 == len(turns) else 20 if last else 9) * STEP
            tail += (-len(samples)) % STEP
            start = cursor + lead
            end = start + len(samples)
            turn.update(
                start=cursor / RATE,
                speech=start / RATE,
                stop=end / RATE,
                end=(end + tail) / RATE,
                time=stamp(cursor, hours=False),
            )
            normalized = samples * min(1.75, 0.86 / max(0.01, np.max(np.abs(samples))))
            audio.writeframes(b"\0" * (2 * lead))
            audio.writeframes((normalized * 32767).astype("<i2").tobytes())
            audio.writeframes(b"\0" * (2 * tail))
            print(
                turn["id"],
                turn["time"],
                round(60 * RATE * len(spoken.split()) / len(samples)),
                key,
                flush=True,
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
    parser.add_argument("models", type=Path)
    parser.add_argument("--out", type=Path, default=HERE.parent / "out")
    parser.add_argument("--script", type=Path, default=HERE / "SCRIPT.md")
    args = parser.parse_args()
    record(args.models, args.out, args.script)
