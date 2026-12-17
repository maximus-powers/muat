"""Fixed open Rosetta banks, checked separately from reserved commitments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.decontamination import canonical_banks, certificate_json
from torch import Tensor
from weight_decoding.decoder_bakeoff_contract import (
    BakeoffSplitManifest,
    SplitRecord,
    verify_subspace_rank_floor,
)

ROOT = Path(__file__).resolve().parent
CONFIGS = (
    Path("/root/configs")
    if ROOT == Path("/root/experiment")
    else ROOT.parents[1] / "weight-decoding/configs"
)
CONFIG: dict[str, Any] = json.loads(
    (CONFIGS / "wire_equivariant_decoder_ablation.json").read_text()
)


def records(name: str, items: tuple[str, ...]) -> tuple[SplitRecord, ...]:
    return tuple(
        SplitRecord.from_text(f"{name}/{i}", text) for i, text in enumerate(items)
    )


def banks(
    reserved: dict[str, tuple[str, ...]] | None = None,
) -> tuple[BakeoffSplitManifest, dict[str, tuple[str, ...]]]:
    cert = (CONFIGS / "decontamination_certificate.json").read_text()
    if certificate_json() != cert or not json.loads(cert)["passed"]:
        raise ValueError("Open bank certificate mismatch")
    prompts = canonical_banks()
    parts = {name: records(name, items) for name, items in prompts.items()}
    for name in ("X_heldout", "G_heldout"):
        if reserved is None:
            # Namespace commitments only. Actual character windows checked after claim.
            token = hashlib.sha256(("reserved/" + name).encode()).hexdigest()
            parts[name] = (SplitRecord(name, token, frozenset([token])),)
        else:
            parts[name] = records(name, reserved[name])
    manifest = BakeoffSplitManifest(**parts)
    verify_subspace_rank_floor(manifest.P_fit, CONFIG["tokens"], CONFIG["width"])
    if (CONFIG["calibration_cap"], CONFIG["retention_cap"]) != (
        manifest.search_ppl_cap,
        manifest.retention_ppl_cap,
    ):
        raise ValueError("Cap drift")
    return manifest, prompts


def inputs(texts: tuple[str, ...], device: str) -> Tensor:
    """Two fixed token features per prompt, independent of target and split."""
    width = CONFIG["width"]
    data = [
        list(hashlib.shake_256(t.encode()).digest(width * CONFIG["tokens"]))
        for t in texts
    ]
    return (
        torch.tensor(data, device=device, dtype=torch.float64).reshape(-1, width)
        - 127.5
    ) / 180
