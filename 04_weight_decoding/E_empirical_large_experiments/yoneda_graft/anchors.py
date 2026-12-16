"""Read the frozen Rosetta bank and prepare disjoint downstream samples."""

import hashlib
import io
import json
import random
import tarfile
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .revisions import ATLAS_ROSETTA_META_SHA256, verify_roster
from .scenes import SCENES
from .splits import SEED

CIFAR = "uoft-cs/cifar100"
MINDS = "PolyAI/minds14"
COMMANDS = "google/speech_commands"
DIGEST = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
URL = (
    "https://storage.googleapis.com/download.tensorflow.org/data/"
    "speech_commands_v0.02.tar.gz"
)
CORE = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
SETS = (MINDS, "speech_commands", "DINOv2 CIFAR-100")
Row = dict[str, Any]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2))
    tmp.replace(path)


def concepts() -> Iterator[Row]:
    rng = random.Random(SEED)
    groups = rng.sample(range(20), 20)
    classes = [rng.sample(names.split(), 5) for names, _ in SCENES]
    for i in range(128):
        group = groups[i % 20]
        name = classes[group][i // 20 % 5]
        cue = SCENES[group][1]
        view = "Close detail" if i >= 100 else "Wide view"
        yield {
            "anchor_id": i, "coarse": group, "label": name,
            "caption": f"{view} of {name.replace('_', ' ')}, {cue}.",
            "audio_repo": COMMANDS if i % 2 else MINDS,
            "audio_config": "v0.02" if i % 2 else "en-US",
            "audio_split": "validation" if i % 4 == 3 else "train",
            "audio_index": i // 4 if i % 2 else i // 2,
        }


def select_commands(
    names: set[str], valid: set[str], test: set[str],
) -> dict[str, list[str]]:
    paths = {n for n in names - test if n.endswith(".wav") and "_nohash_" in n}
    rng = random.Random(SEED)
    selected = {
        "train": rng.sample(sorted(paths - valid), 32),
        "validation": rng.sample(sorted(paths & valid), 32),
    }
    selected["test"] = [
        p for command in CORE
        for p in rng.sample(sorted(n for n in test if n.startswith(command + "/")), 20)
    ]
    return selected


def commands() -> dict[str, list[tuple[str, bytes]]]:
    with tempfile.TemporaryFile() as file:
        sha = hashlib.sha256()
        with urllib.request.urlopen(URL, timeout=120) as stream:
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

            splits = select_commands(
                set(members), set(read("validation_list.txt").decode().splitlines()),
                set(read("testing_list.txt").decode().splitlines()),
            )
            chosen = [name for paths in splits.values() for name in paths]
            clips = {
                name: read(name)
                for name in sorted(chosen, key=lambda n: members[n].offset)
            }
            return {s: [(p, clips[p]) for p in names] for s, names in splits.items()}


def dataset(repo: str, revision: str, split: str) -> Any:
    from datasets import Audio, load_dataset

    # Only data builders. SafeTensors applies to pretrained model weights.
    rows = load_dataset(
        repo, "en-US" if repo == MINDS else None, split=split, revision=revision,
        token=False, trust_remote_code=False,
    )
    return rows.cast_column("audio", Audio(decode=False)) if repo == MINDS else rows


def write_clip(path: Path, clip: bytes) -> None:
    import soundfile as sf
    from scipy.signal import resample_poly

    wave, sr = sf.read(io.BytesIO(clip), dtype="float32")
    if wave.ndim != 1:
        raise ValueError("Expected mono speech")
    sf.write(path, resample_poly(wave, 16000, sr)[:29 * 16000], 16000)


def bank(volume: Path) -> tuple[Path, Row, str]:
    root = volume / "atlas_v1"
    raw = (root / "rosetta_meta.json").read_bytes()
    if not (root / "media").is_dir():
        raise FileNotFoundError(root / "media")
    if digest(raw) != ATLAS_ROSETTA_META_SHA256:
        raise ValueError("Unexpected Rosetta manifest digest")
    verify_roster(root)
    meta = json.loads(raw)
    if (meta["seed"], meta["speech_commands_sha256"], meta["image_split"]) != (
        SEED, DIGEST, "train"
    ):
        raise ValueError("Wrong anchor provenance")
    sha = hashlib.sha256(raw)
    for row, expected in zip(meta["anchors"], concepts(), strict=True):
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Unexpected concept")
        for ext in ("png", "wav"):
            sha.update((root / "media" / f"{row['anchor_id']}.{ext}").read_bytes())
    return root / "media", meta, sha.hexdigest()


def balanced(labels: list[int], groups: int, n: int, excluded: set[int]) -> list[int]:
    rng = random.Random(SEED)
    return [
        i for group in range(groups)
        for i in rng.sample(
            [j for j, v in enumerate(labels) if v == group and j not in excluded],
            n,
        )
    ]


def check_disjoint(rows: list[Row], indices: set[str], hashes: set[str]) -> None:
    seen = set(indices)
    for row in rows:
        if row["index"] in seen or row["sha256"] in hashes:
            raise ValueError("Duplicate index or anchor content in evaluation set")
        seen.add(row["index"])


def vocabularies(speech: Any, images: Any) -> dict[str, list[str]]:
    return {
        MINDS: [n.replace("_", " ") for n in speech.features["intent_class"].names],
        SETS[1]: sorted(CORE),
        SETS[2]: [n.replace("_", " ") for n in images.features["coarse_label"].names],
    }


def command_groups(anchors: list[Row]) -> tuple[list[str], list[str]]:
    seen = {row["audio_cue"] for row in anchors[1::2]} & set(CORE)
    unseen = sorted(set(CORE) - seen)
    if unseen != ["left", "off"]:
        raise ValueError("Unexpected command calibration split")
    return sorted(seen), unseen


def validate_sets(
    tables: dict[str, list[Row]], labels: dict[str, list[str]],
    indices: set[str], hashes: set[str],
) -> None:
    for task, groups, count in zip(SETS, (14, 10, 20), (10, 20, 10), strict=True):
        rows = tables[task]
        counts = Counter(row["label"] for row in rows)
        if len(counts) != groups or set(counts.values()) != {count}:
            raise ValueError(f"Unexpected class balance for {task}")
        if len(labels[task]) != groups or set(labels[task]) != set(counts):
            raise ValueError(f"Labels outside frozen schema for {task}")
        check_disjoint(rows, indices, hashes)


def held_out(
    root: Path, media: Path, meta: Row, stamp: str,
) -> tuple[dict[str, list[Row]], dict[str, list[str]]]:
    from PIL import Image

    path = root / "held_out.json"
    dest = root / "held_out"
    dest.mkdir(exist_ok=True)
    anchors = meta["anchors"]
    hashes = {row["audio_sha256"] for row in anchors}
    indices = {f"train/{row['image_index']}" for row in anchors}
    for row in anchors:
        with Image.open(media / f"{row['anchor_id']}.png") as image:
            hashes.add(digest(image.convert("RGB").tobytes()))
        if row["audio_repo"] == COMMANDS:
            indices.add(row["audio_source"])
    if path.is_file():
        cached = json.loads(path.read_text())
        if cached["stamp"] == stamp:
            validate_sets(
                cached["sets"], cached["vocabularies"],
                indices | set(cached["excluded"]), hashes,
            )
            for rows in cached["sets"].values():
                for row in rows:
                    if digest((dest / row["file"]).read_bytes()) != row["file_sha"]:
                        raise ValueError("Evaluation file changed")
            return cached["sets"], cached["vocabularies"]

    rev = meta["revisions"]
    speech = dataset(MINDS, rev[MINDS], "train")
    images = dataset(CIFAR, rev[CIFAR], "test")
    labels = vocabularies(speech, images)
    excluded = random.Random(SEED).sample(range(len(speech)), 64)
    for row in anchors[::2]:
        audio = speech[excluded[row["audio_index"]]]["audio"]["bytes"]
        if digest(audio) != row["audio_sha256"]:
            raise ValueError("Speech index drift")
    reserved = [f"en-US/{i}" for i in excluded]
    indices.update(reserved)
    tables: dict[str, list[Row]] = {key: [] for key in SETS}
    for i in balanced(speech["intent_class"], 14, 10, set(excluded)):
        record = speech[i]
        label = speech.features["intent_class"].int2str(record["intent_class"])
        clip = record["audio"]["bytes"]
        file = f"intent_{i}.wav"
        write_clip(dest / file, clip)
        tables[MINDS].append({
            "index": f"en-US/{i}", "sha256": digest(clip), "file": file,
            "label": label.replace("_", " "), "description": record["transcription"],
        })
    clips = commands()
    reserved_paths = {n for s in ("train", "validation") for n, _ in clips[s]}
    if reserved_paths != {row["audio_source"] for row in anchors[1::2]}:
        raise ValueError("Speech command anchor drift")
    for j, (name, clip) in enumerate(clips["test"]):
        file = f"command_{j}.wav"
        write_clip(dest / file, clip)
        label = name.split("/")[0]
        tables[SETS[1]].append({
            "index": name, "sha256": digest(clip), "file": file,
            "label": label, "description": label,
        })
    for i in balanced(images["coarse_label"], 20, 10, set()):
        image = images[i]["img"].convert("RGB")
        file = f"test_{i}.png"
        image.save(dest / file)
        label = images.features["coarse_label"].int2str(images[i]["coarse_label"])
        fine = images.features["fine_label"].int2str(images[i]["fine_label"])
        tables[SETS[2]].append({
            "index": f"test/{i}", "sha256": digest(image.tobytes()), "file": file,
            "label": label.replace("_", " "),
            "description": "crab" if fine == "cra" else fine.replace("_", " "),
        })
    validate_sets(tables, labels, indices, hashes)
    for rows in tables.values():
        for row in rows:
            row["file_sha"] = digest((dest / row["file"]).read_bytes())
    save_json(path, {
        "stamp": stamp, "sets": tables, "excluded": reserved, "vocabularies": labels,
    })
    return tables, labels
