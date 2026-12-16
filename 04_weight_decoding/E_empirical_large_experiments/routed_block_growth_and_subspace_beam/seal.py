"""Bind the development data, fitted factors, code and future scoring contract."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from safetensors import safe_open

from circuits import BASE
from collect import PINS, RECEIVERS
from develop import RESULTS, check_inputs, grid
from panel import ANCHORS, CLAIM, COUNTS, ROOT, STATE, commitments, digest, stream

MANIFEST = RESULTS / "dev_freeze_manifest.json"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"
PLAN: dict[str, Any] = {
    "receiver": "smol",
    "A": "routed minus same-rank merged accuracy, routed anchor ratio <= 1.005",
    "B": "greedy minus selected beam forward KL at depth 4, beam minus greedy accuracy reported alongside",
    "secondary": "Deep greedy depth 16 and Qwen comparisons are descriptive",
    "draws": 10000,
    "seed": 37829,
    "alpha": 0.025 / 2,
    "domains": 4,
    "items_per_domain": 64,
    "decision": "Positive one-sided paired stratified percentile lower bound, conditional on the anchor gate for A",
}


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p: Path) -> dict[str, Any]:
    obj = json.loads(p.read_text())
    if not isinstance(obj, dict):
        raise TypeError(p)
    return obj


def write(p: Path, obj: Any) -> None:
    p.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sums(files: list[Path], base: Path) -> dict[str, str]:
    return {str(p.relative_to(base)): sha(p) for p in sorted(files)}


def checksum(files: list[Path], base: Path) -> str:
    return "".join(f"{h}  {p}\n" for p, h in sums(files, base).items())


def sources() -> list[Path]:
    return [*ROOT.glob("*.py"), ROOT / "README.md", *RESULTS.glob("validation*")]


def stage_files() -> list[Path]:
    return [*SCORER.glob("*.py"), SCORER / "README.md"]


def inputs() -> list[Path]:
    return [
        STATE / "lexicon.json",
        *(STATE / (k + ".safetensors") for k in PINS),
        *(
            STATE / n / f"{m}_{k}_{b}_{keep}.safetensors"
            for n in RECEIVERS
            for m, k, b, keep in grid()
        ),
    ]


def require_sealed() -> None:
    if CLAIM.exists() or CLAIM.is_symlink():
        raise PermissionError("Unseal claim present")


def report(name: str) -> dict[str, Any]:
    return read(RESULTS / f"validation_{name}.json")


def selection() -> dict[str, list[str]]:
    result = {}
    for name in RECEIVERS:
        data = report(name)
        ids = {row["id"] for row in data["rows"]}
        if (
            ids != {BASE, *(f"{m}_{k}_{b}_{keep}" for m, k, b, keep in grid())}
            or len(data["boundary"]) != 45
        ):
            raise ValueError("Incomplete grid")
        if any(row["anchor_fpr"] for row in data["boundary"] if row["offset"] == 0):
            raise ValueError("Anchor violations")
        result[name] = data["selected"]
    return result


def audit() -> dict[str, Any]:
    groups = {
        split: [digest(text) for text in stream(split)]
        for split in ("fit", "screen", "probe", "val")
    }
    n = sum(map(len, groups.values()))
    observed = {}
    for name in PINS:
        with safe_open(STATE / (name + ".safetensors"), framework="pt") as f:
            shape = f.get_slice("task").get_shape()
            observed[name] = shape
            if shape[-2] != n:
                raise ValueError("Unexpected model rows")
    return {
        "shapes": observed,
        "prompts": groups,
        "anchors": [digest(text) for text in ANCHORS],
        "counts": {s: len(groups.get(s, [])) for s in ("fit", *COUNTS)},
    }


def manifest() -> dict[str, Any]:
    require_sealed()
    check_inputs()
    return {
        "plan": PLAN,
        "splits": commitments(),
        "models": {k: list(v) for k, v in PINS.items()},
        "selected": selection(),
        "claim": str(CLAIM),
        "sources": sums(sources(), ROOT),
        "cache": sums(inputs(), STATE),
        "stage1_access": audit(),
        "environment": {
            pkg: version(pkg)
            for pkg in (
                "torch",
                "safetensors",
                "transformers",
                "behavioral-algebra",
                "weight-decoding",
            )
        },
        "dependencies": sums(
            [
                ROOT.parents[1] / "weight-decoding/src/weight_decoding/stream.py",
                *(
                    ROOT.parents[2]
                    / "03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra"
                    / file
                    for file in ("diagnostics.py", "types.py")
                ),
            ],
            ROOT.parents[2],
        ),
    }


def binding() -> dict[str, Any]:
    return {
        "manifest": sha(MANIFEST),
        "scorer": sums(stage_files(), SCORER),
        "claim": str(CLAIM),
        "plan": PLAN,
    }


def lists() -> dict[Path, str]:
    stage = [*stage_files(), BINDING]
    other = [
        *sources(),
        MANIFEST,
        MANIFEST.with_suffix(".sha256"),
        *stage,
        SCORER / "SHA256SUMS_STAGE2",
    ]
    return {
        SCORER / "SHA256SUMS_STAGE2": checksum(stage, SCORER),
        ROOT / "SHA256SUMS": checksum(other, ROOT),
    }


def verify() -> dict[str, Any]:
    current = manifest()
    if read(MANIFEST) != current or MANIFEST.with_suffix(
        ".sha256"
    ).read_text().strip() != sha(MANIFEST):
        raise ValueError("Manifest mismatch")
    if read(BINDING) != binding():
        raise ValueError("Scorer mismatch")
    for path, expected in lists().items():
        if path.read_text() != expected:
            raise ValueError(path)
    require_sealed()
    return current


def freeze() -> None:
    write(MANIFEST, manifest())
    MANIFEST.with_suffix(".sha256").write_text(sha(MANIFEST) + "\n")
    write(BINDING, binding())
    (SCORER / "SHA256SUMS_STAGE2").write_text(
        checksum([*stage_files(), BINDING], SCORER)
    )
    for p, content in lists().items():
        p.write_text(content)
    verify()


if __name__ == "__main__":
    freeze()
