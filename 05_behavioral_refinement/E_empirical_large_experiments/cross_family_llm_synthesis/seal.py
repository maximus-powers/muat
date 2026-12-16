"""Deterministic split commitments and artifact seals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from behavioral_refinement import build_hashed_split_spec
from torch import Tensor

from benchmark import ANCHORS, Item, digest, partition
from models import LOCK, PINS, SEALED, STATE

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"
HUB = Path("/vol/hf_cache/hub")
PACKAGE = ROOT.parents[1] / "behavioral-refinement/src/behavioral_refinement"


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    content = json.loads(path.read_text())
    if not isinstance(content, dict):
        raise TypeError(path)
    return content


def check_seal() -> None:
    if LOCK.exists() or any(
        (HUB / ("models--" + PINS[k][0].replace("/", "--"))).exists() for k in SEALED
    ):
        raise PermissionError("Stage 1 requires untouched scale caches and lock")


def check_splits(parts: dict[str, list[Item]]) -> dict[str, Any]:
    ids = partition()
    key_hashes = {s: [digest(f"{d}/{i}") for d, i in group] for s, group in ids.items()}
    if len({x for group in key_hashes.values() for x in group}) != 640:
        raise ValueError("Nonunique identities")
    hashes = {
        s: [digest(item.query.prompt) for item in group] for s, group in parts.items()
    }
    all_hashes = [x for group in hashes.values() for x in group] + [
        digest(p) for p in ANCHORS
    ]
    if len(set(all_hashes)) != len(all_hashes):
        raise ValueError("Duplicate prompt or anchor")

    def rows(s: str) -> Tensor:
        return torch.tensor(
            [list(bytes.fromhex(x)) for x in hashes.get(s, key_hashes[s])],
            dtype=torch.uint8,
        )

    build_hashed_split_spec(
        key_hashes["probe"],
        key_hashes["fit"],
        key_hashes["val"],
        key_hashes["heldout"],
        rows("probe"),
        rows("fit"),
        rows("val"),
        rows("heldout"),
    )
    return {
        "identity": key_hashes,
        "prompt_sha256": hashes,
        "anchors": [digest(a) for a in ANCHORS],
    }


def integrity(files: dict[str, str], folder: Path) -> None:
    for name, expected in files.items():
        if sha(folder / name) != expected:
            raise ValueError(f"Digest mismatch for {name}")


def checksums(folder: Path, files: list[Path], name: str) -> None:
    (folder / name).write_text(
        "".join(f"{sha(p)}  {p.relative_to(folder)}\n" for p in sorted(files))
    )


def verify() -> dict[str, Any]:
    check_seal()
    actual = sha(MANIFEST)
    if actual != MANIFEST.with_suffix(".sha256").read_text().strip():
        raise ValueError("Manifest digest mismatch")
    cfg = read_json(MANIFEST)
    binding = read_json(BINDING)
    if (
        binding["manifest"] != actual
        or binding["contrasts"] != cfg["contrasts"]
        or cfg["models"] != PINS
    ):
        raise ValueError("Binding mismatch")
    integrity(cfg["cache"], STATE)
    integrity(cfg["sources"], ROOT)
    integrity(cfg["package"], PACKAGE)
    integrity(cfg["weights"], HUB)
    integrity(binding["scorer"], SCORER)
    return cfg
