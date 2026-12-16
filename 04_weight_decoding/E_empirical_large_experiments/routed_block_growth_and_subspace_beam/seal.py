"""Bind the development data, fitted factors, code and future scoring contract."""

from __future__ import annotations

import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path
from typing import Any

from safetensors import safe_open

from circuits import BASE, ISO, MERGED, ROUTED, float_count
from collect import PINS, RECEIVERS
from develop import DEPTHS, RESULTS, check_inputs, grid
from evaluate import load, prose_table
from panel import (
    ANCHORS,
    CLAIM,
    COUNTS,
    ROOT,
    STATE,
    commitments,
    digest,
    prose_panels,
    stream,
)

MANIFEST = RESULTS / "dev_freeze_manifest.json"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"
PLAN: dict[str, Any] = {
    "receiver": "smol",
    "A": "routed minus same-rank merged accuracy, routed anchor ratio <= 1.005",
    "B": "greedy minus selected beam forward KL at depth 4, beam minus greedy accuracy reported alongside",
    "matched_control": "Descriptive paired routed minus iso_param_fixed_backbone_gsvd accuracy at the routed K for each receiver. Survival requires a positive 1.25th percentile lower bound and both calibration ratios <= 1.005.",
    "prose": "Frozen selected router. Report token and passage firing before step scaling and native next-token PPL ratios on all three panels. No selection on diagnostic prose.",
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
        *(STATE / f"prose_{n}.safetensors" for n in RECEIVERS),
        *(STATE / n / f"{ISO}_{k}_1_1.safetensors" for n in RECEIVERS for k in DEPTHS),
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


def check_controls(name: str, data: dict[str, Any]) -> None:
    chosen = data["selected"]
    if (
        len(chosen) != 6
        or chosen[0] not in {f"{ROUTED}_{k}_1_1" for k in DEPTHS}
        or chosen[1] != chosen[0].replace(ROUTED, MERGED)
        or chosen[-1] != chosen[0].replace(ROUTED, ISO)
    ):
        raise ValueError("Unmatched selection")
    with safe_open(STATE / f"prose_{name}.safetensors", framework="pt") as cache:
        if cache.metadata() != {
            "revision": PINS[name][1],
            "panels": digest(json.dumps(prose_panels())),
            "router": chosen[0],
        }:
            raise ValueError("Prose provenance")
    summary = load(f"prose_{name}")
    diagnostics = prose_table(summary, load(f"{name}/{chosen[0]}"))
    if (
        diagnostics != data["prose"]
        or diagnostics["calibration_anchors"]["firing_tokens"]
        or diagnostics["calibration_anchors"]["tokens"] != data["anchor_tokens"]
    ):
        raise ValueError("Prose replay")
    rows = {row["id"]: row for row in data["rows"]}
    if any(key not in rows or "floats" not in rows[key] for key in chosen):
        raise ValueError("Missing selected arm")
    for k in DEPTHS:
        iso = rows[f"{ISO}_{k}_1_1"]
        routed = rows[f"{ROUTED}_{k}_1_1"]
        for row in (iso, routed, rows[f"{MERGED}_{k}_1_1"]):
            if row["floats"] != float_count(load(f"{name}/{row['id']}")):
                raise ValueError("Incorrect float count")
        ratio = math.exp(float(summary[iso["id"]] - summary[BASE]))
        if (
            iso["floats"] != routed["floats"]
            or ratio != iso["anchor_ppl_ratio"]
            or iso["admissible"] != (ratio <= 1.005)
        ):
            raise ValueError("Unmatched budget or calibration ratio")


def selection() -> dict[str, list[str]]:
    result = {}
    for name in RECEIVERS:
        data = report(name)
        ids = {row["id"] for row in data["rows"]}
        if (
            ids
            != {
                BASE,
                *(f"{m}_{k}_{b}_{keep}" for m, k, b, keep in grid()),
                *(f"{ISO}_{k}_1_1" for k in DEPTHS),
            }
            or len(ids) != len(data["rows"])
            or len(data["boundary"]) != 45
        ):
            raise ValueError("Incomplete grid")
        if any(row["anchor_fpr"] for row in data["boundary"] if row["offset"] == 0):
            raise ValueError("Anchor violations")
        check_controls(name, data)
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
        "prose_panels": {
            key: [digest(t) for t in texts] for key, texts in prose_panels().items()
        },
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
        SCORER / "SHA256SUMS_STAGE2": checksum(stage, ROOT),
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
    (SCORER / "SHA256SUMS_STAGE2").write_text(checksum([*stage_files(), BINDING], ROOT))
    for p, content in lists().items():
        p.write_text(content)
    verify()


if __name__ == "__main__":
    freeze()
