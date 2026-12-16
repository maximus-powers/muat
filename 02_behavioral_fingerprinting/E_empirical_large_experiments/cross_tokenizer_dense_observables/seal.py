"""Recompute the development commitments without constructing reserved rows."""

from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from typing import Any

from bank import COUNTS, anchors, development, digest, hashes, split_ids
from develop import select
from runtime import ARMS, BASE, CHOICE, ROOT, ROSTER, STATE

PACKAGE = ROOT.parents[1] / "behavioral-fingerprinting"
MANIFEST = ROOT / "dev_freeze_manifest.json"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"
DRAW_COUNT = 10000
SEED = 571
CLAIM = "unseal.claim"
OUTPUT = "heldout_receipt.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, data: Any) -> None:
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def check_unused(state: Path) -> None:
    if any(os.path.lexists(state / n) for n in (CLAIM, OUTPUT)):
        raise FileExistsError("Scoring has already been claimed")


def claim(state: Path, pin: str) -> None:
    check_unused(state)
    with (state / CLAIM).open("x") as f:
        f.write(pin + "\n")
        f.flush()
        os.fsync(f.fileno())


def development_hashes() -> set[str]:
    known = {digest(s) for s in anchors()}
    if len(known) != 64:
        raise ValueError("Anchor collision")
    for k in ("screen", "probe", "fit", "val"):
        group = hashes(development(k))
        if group & known:
            raise ValueError("Development text collision")
        known.update(group)
    return known


def sources() -> dict[str, str]:
    files = [
        *ROOT.glob("*.py"),
        ROOT / "README.md",
        ROOT / "pytest.ini",
        *(
            ROOT / (s + ".json")
            for s in (
                "roster",
                "lexicon",
                "components",
                "validation",
                "diagnostics",
                "stream",
            )
        ),
        PACKAGE / "pyproject.toml",
        *(PACKAGE / "src" / "behavioral_fingerprinting").glob("*.py"),
    ]
    return {os.path.relpath(p, ROOT): sha(p) for p in files}


def snapshots() -> dict[str, dict[str, str]]:
    result = {}
    for repo, rev in ROSTER.items():
        folder = (
            Path(os.environ["HF_HOME"])
            / "hub"
            / ("models--" + repo.replace("/", "--"))
            / "snapshots"
            / rev
        )
        result[repo] = {
            p.name: sha(p)
            for p in folder.iterdir()
            if p.suffix in (".json", ".txt", ".model", ".safetensors")
        }
        if "model.safetensors" not in result[repo]:
            raise ValueError("Missing checkpoint")
    return result


def manifest() -> dict[str, Any]:
    ids = split_ids()
    assigned = [i for group in ids.values() for i in group]
    if (
        len(set(assigned)) != len(assigned)
        or {k: len(v) for k, v in ids.items()} != COUNTS
    ):
        raise ValueError("Split assignment changed")
    report = json.loads((ROOT / "validation.json").read_text())
    table = report["table"]
    if set(table) != set(ARMS) or any(not 0 < table[k]["ratio"] <= 1.01 for k in ARMS):
        raise ValueError("Anchor gate failed")
    if select(table) != report["selected"]:
        raise ValueError("Candidate selection mismatch")
    return {
        "base": "d8ecc72a00580078c34d4342dfab3d80cc17fa9f",
        "counts": COUNTS,
        "ids": {k: digest(json.dumps(v)) for k, v in ids.items()},
        "development_hash": digest("".join(sorted(development_hashes()))),
        "versions": {
            k: version(k)
            for k in (
                "behavioral-fingerprinting",
                "torch",
                "transformers",
                "numpy",
                "safetensors",
                "accelerate",
            )
        },
        "inputs": sources(),
        "snapshots": snapshots(),
        "edits": {k: sha(STATE / f"{k}.safetensors") for k in ARMS if k != BASE},
        "primary": {
            "left": report["selected"],
            "right": CHOICE,
            "metric": "paired accuracy difference",
            "rank": 8,
            "max_ratio": 1.01,
            "seed": SEED,
            "draws": DRAW_COUNT,
            "strata": "domain",
            "interval": 0.95,
        },
    }


def binding() -> dict[str, Any]:
    return {
        "manifest": sha(MANIFEST),
        "primary": json.loads(MANIFEST.read_text())["primary"],
        "single_use": True,
        "scorer": {
            p.name: sha(p) for p in [*SCORER.glob("*.py"), SCORER / "README.md"]
        },
    }


def sums(d: dict[str, str]) -> str:
    return "".join(f"{v}  {k}\n" for k, v in sorted(d.items()))


def checks() -> tuple[str, str]:
    return sums({**sources(), MANIFEST.name: sha(MANIFEST)}), sums(
        {**binding()["scorer"], BINDING.name: sha(BINDING)}
    )


def verify(pin: str | None = None) -> None:
    check_unused(STATE)
    if pin is not None and sha(BINDING) != pin:
        raise ValueError("External binding mismatch")
    if (
        json.loads(BINDING.read_text()) != binding()
        or json.loads(MANIFEST.read_text()) != manifest()
    ):
        raise ValueError("Frozen inputs differ")
    if checks() != (
        (ROOT / "SHA256SUMS").read_text(),
        (SCORER / "SHA256SUMS_STAGE2").read_text(),
    ):
        raise ValueError("Checksum list differs")
