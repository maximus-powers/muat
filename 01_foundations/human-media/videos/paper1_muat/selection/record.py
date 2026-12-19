"""Record uncached Orpheus lines using the film's original Zac preset."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np
from narrate import HERE, RATE, SECTIONS, pronounce, read_script, script_for, take_id

MODEL_DIGEST = "9a01ea76b66dd66d08a0952ed72932f0ecce59db3d5c9b1a33621ff7200ba531"


def record(model: Path, takes: Path, threads: int, section: int | None) -> None:
    turns = read_script(script_for(HERE / "SCRIPT.md", section), section)
    takes.mkdir(parents=True, exist_ok=True)
    pending = [t for t in turns if not (takes / (take_id(t["text"]) + ".wav")).exists()]
    if not pending:
        return
    with model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_DIGEST:
            raise ValueError("Expected the Orpheus 3B 0.1 FT Q8_0 checkpoint")
    # The shared film module runs SNAC and checks each candidate with Whisper.
    sys.path.insert(0, str(HERE.parent / "scenes"))
    from paper1_speech import Listener, Orpheus, read_line
    from scipy.signal import resample_poly

    engine = Orpheus(str(model), "hubertsiuzdak/snac_24khz", threads)
    listener = Listener()
    for turn in pending:
        key = take_id(turn["text"])
        pcm, report = read_line(engine, listener, pronounce(turn["text"]), "zac")
        samples = np.clip(resample_poly(pcm, 1, 2), -1, 1)
        (takes / f"{key}.json").write_text(json.dumps(report, indent=2))
        with wave.open(str(takes / f"{key}.wav"), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes((samples * 32767).astype("<i2").tobytes())
        print(turn["id"], key, [r["match"] for r in report], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("takes", type=Path)
    parser.add_argument("--section", type=int, choices=SECTIONS)
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    record(args.model, args.takes, args.threads, args.section)
