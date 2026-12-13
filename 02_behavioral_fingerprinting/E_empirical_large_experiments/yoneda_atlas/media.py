"""Resolve data once, store only the 128 selected inputs and their provenance."""

from __future__ import annotations

import hashlib
import io
import json
import random
import tarfile
import tempfile
import urllib.request
from dataclasses import asdict
from pathlib import Path

from behavioral_fingerprinting.rosetta_probes import (
    CIFAR,
    COMMANDS,
    MINDS,
    SEED,
    RosettaProbeBank,
)

# Upstream data archive used by google/speech_commands v0.02.
SOURCE = "https://storage.googleapis.com/download.tensorflow.org/data/"
ARCHIVE = "speech_commands_v0.02.tar.gz"
DIGEST = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"


def _commands() -> dict[str, list[tuple[str, bytes]]]:
    # The Hub repository ships a dataset script. Never import or execute it.
    with tempfile.TemporaryFile() as file:
        sha = hashlib.sha256()
        with urllib.request.urlopen(SOURCE + ARCHIVE, timeout=120) as stream:
            while block := stream.read(1024 * 1024):
                sha.update(block)
                file.write(block)
        if sha.hexdigest() != DIGEST:
            raise ValueError("Unexpected speech archive")
        file.seek(0)
        with tarfile.open(fileobj=file, mode="r:gz") as data:
            members = {m.name.removeprefix("./"): m for m in data if m.isfile()}

            def read(name: str) -> bytes:
                return data.extractfile(members[name]).read()

            valid = set(read("validation_list.txt").decode().splitlines())
            test = set(read("testing_list.txt").decode().splitlines())
            paths = {
                p for p in members
                if p.endswith(".wav") and "_nohash_" in p and p not in test
            }
            rng = random.Random(SEED)
            splits = {
                "train": rng.sample(sorted(paths - valid), 32),
                "validation": rng.sample(sorted(paths & valid), 32),
            }
            chosen = sum(splits.values(), [])
            clips = {
                name: read(name)
                for name in sorted(chosen, key=lambda n: members[n].offset)
            }
            return {s: [(p, clips[p]) for p in names] for s, names in splits.items()}


def prepare(root: Path) -> None:
    import soundfile as sf
    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi
    from scipy.signal import resample_poly

    bank = RosettaProbeBank()
    dest = root / "media"
    dest.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=False)
    revisions = {r: api.dataset_info(r).sha for r in (CIFAR, MINDS, COMMANDS)}
    images = load_dataset(
        CIFAR, split="train", revision=revisions[CIFAR], token=False,
        trust_remote_code=False,
    )
    fine = images.features["fine_label"]
    labels = [fine.int2str(i) for i in images["fine_label"]]
    indices = bank.image_indices(labels, images["coarse_label"])
    speech = load_dataset(
        MINDS, "en-US", split="train", revision=revisions[MINDS], token=False,
        trust_remote_code=False,
    ).cast_column("audio", Audio(decode=False))
    minds = random.Random(SEED).sample(range(len(speech)), 64)
    commands = _commands()
    rows = []
    for anchor, index in zip(bank.concepts, indices, strict=True):
        path = dest / str(anchor.anchor_id)
        images[index]["img"].save(path.with_suffix(".png"))
        if anchor.audio_repo == MINDS:
            record = speech[minds[anchor.audio_index]]
            source = record["path"]
            clip = record["audio"]["bytes"]
            cue = record["transcription"]
        else:
            source, clip = commands[anchor.audio_split][anchor.audio_index]
            cue = source.split("/")[0]
        wave, sr = sf.read(io.BytesIO(clip), dtype="float32")
        if wave.ndim != 1:
            raise ValueError("Expected mono speech")
        wave = resample_poly(wave, 16000, sr)[: 29 * 16000]
        sf.write(path.with_suffix(".wav"), wave, 16000)
        rows.append({
            **asdict(anchor), "image_index": index, "audio_source": source,
            "audio_cue": cue, "audio_sha256": hashlib.sha256(clip).hexdigest(),
        })
    manifest = {
        "version": bank.version, "seed": SEED, "revisions": revisions,
        "speech_commands_sha256": DIGEST, "image_split": "train", "anchors": rows,
        "diagnostics": [asdict(p) for p in bank.diagnostics],
    }
    tmp = root / "rosetta_meta.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(root / "rosetta_meta.json")
