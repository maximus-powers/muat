"""Bind content, package source trees and fitted tensors without Git metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from analysis_plan import ARMS
from score_frozen import (
    BINDING,
    HERE,
    MANIFEST,
    RESULTS,
    SCORER,
    binding,
    canonical,
    checksums,
    digest,
    scorer_files,
    sources,
)

ROOT = Path("/vol/refinement_state/elastic_dense_expansion_and_repacking_1b_8b")
PACKAGES = {
    "02_behavioral_fingerprinting/behavioral-fingerprinting": "0.6.0",
    "03_behavioral_algebra/behavioral-algebra": "0.4.0",
    "04_weight_decoding/weight-decoding": "0.8.0",
}


def packages() -> dict[str, Any]:
    import tomllib

    output = {}
    for path, version in PACKAGES.items():
        package = HERE.parents[2] / path
        metadata = package / "pyproject.toml"
        if tomllib.loads(metadata.read_text())["project"]["version"] != version:
            raise ValueError(path)
        paths = [
            metadata,
            *[
                p
                for p in (package / "src").rglob("*")
                if p.is_file()
                and not any(s.endswith((".egg-info", "__pycache__")) for s in p.parts)
            ],
        ]
        tree = {str(p.relative_to(package)): digest(p) for p in paths}
        output[path] = {
            "version": version,
            "sha256": hashlib.sha256(canonical(tree).encode()).hexdigest(),
        }
    return output


def freeze() -> None:
    if list(RESULTS.glob("heldout_*")):
        raise ValueError("Scored tree")
    records = {arm: json.loads((ROOT / f"{arm}.json").read_text()) for arm in ARMS[1:]}
    if (
        {records[k]["bytes"] for k in ARMS[2:]} != {453033984}
        or records["repack"]["bytes"] != 0
        or any(
            r["drift"] != 0 or sum(r["ledger"].values()) != r["bytes"]
            for r in records.values()
        )
    ):
        raise ValueError("Capacity or drift")
    summary = json.loads((RESULTS / "validation_summary.json").read_text())
    required = (
        {
            f"{j}.{split}.pt"
            for j in range(10)
            for split in ("probe", "fit", "validation")
        }
        | {f"{arm}.pt" for arm in ARMS[1:]}
        | {"router.pt"}
    )
    if required != {p.name for p in ROOT.glob("*.pt")}:
        raise ValueError("Incomplete study state")
    if any(
        not 0.05 < score < 0.95
        for donor in summary["domain"].values()
        for score in donor.values()
    ):
        raise ValueError("Saturated panel")
    if any(
        summary["prose_ratios"][arm]["task_fire_rate"] == 0
        for arm in ("contrastive", "cosine")
    ):
        raise ValueError("Inactive router")
    records["base"] = {"bytes": 0, "drift": 0, "ledger": {}}
    manifest = {
        "base_stack_bytes": 3221422080,
        "training": {
            "nonlinear_passes": 2,
            "batch_size": 8,
            "probe_rows": 64,
            "fit_rows": 128,
            "projection_groups": 3,
            "anchor_lambda": 0.0625,
            "repacks": 24,
            "retries": 0,
        },
        "sources": {str(p.relative_to(HERE)): digest(p) for p in sources()},
        "models": json.loads((HERE / "pins.json").read_text()),
        "packages": packages(),
        "fitted": {p.name: digest(p) for p in ROOT.glob("*.pt")},
        "root": str(ROOT),
        "records": records,
        "selected": summary["selected"],
        "gpu": "L40S",
        "torch": "2.8.0",
        "transformers": "4.57.3",
        "retries": 0,
        "items_per_family": 15,
        "draws": 10000,
    }
    MANIFEST.write_text(canonical(manifest))
    BINDING.write_text(canonical(binding()))
    stage = SCORER / "SHA256SUMS_STAGE2"
    stage.write_text(checksums(scorer_files()))
    (HERE / "SHA256SUMS").write_text(
        checksums([*sources(), MANIFEST, *scorer_files(), stage])
    )


if __name__ == "__main__":
    freeze()
