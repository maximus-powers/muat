"""Verify a sealed freeze and define the paired statistic. No Stage 2 entry point."""

import json

import torch
from torch import Tensor

from .data import CFG, ROOT, STATE, Record, digest


def paired_difference(behavior: Tensor, noise: Tensor) -> Record:
    if (
        behavior.shape != (len(CFG["draws"]), 8)
        or behavior.shape != noise.shape
        or not (behavior.isfinite() & noise.isfinite()).all()
    ):
        raise ValueError("Expected two complete paired draws over eight tasks")
    delta = (behavior - noise).double().mean(0).cpu()
    index = torch.randint(
        8, (10000, 8), generator=torch.Generator().manual_seed(CFG["bootstrap"])
    )
    interval = (
        delta[index].mean(1).quantile(torch.tensor([0.025, 0.975], dtype=torch.float64))
    )
    return {
        "tasks": delta.tolist(),
        "mean": float(delta.mean()),
        "descriptive_95": interval.tolist(),
    }


def verify() -> None:
    manifest = ROOT / "results/dev_freeze_manifest.json"
    if digest(manifest) != manifest.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Manifest changed")
    report = json.loads(manifest.read_text())
    if report["config"] != CFG or any(report["seal"].values()):
        raise ValueError("Invalid freeze")
    source = json.loads((ROOT / "UPSTREAM_PROVENANCE.json").read_text())
    for key, value in {**report["sources"], **source["sha256"]}.items():
        if digest(ROOT / key) != value:
            raise ValueError(key)
    external = {
        "controls.pt": report["controls_sha256"],
        "selection.json": report["selection_sha256"],
    }
    for fits in report["training"].values():
        for record in fits.values():
            if "checkpoint" in record:
                external[record["checkpoint"]] = record["sha256"]
    for key, value in external.items():
        if digest(STATE / key) != value:
            raise ValueError(key)
    for directory in (STATE, ROOT / "results"):
        if any(directory.glob("*unseal*")) or any(directory.glob("*heldout*")):
            raise ValueError("Unexpected scoring artifact")
    print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    verify()
