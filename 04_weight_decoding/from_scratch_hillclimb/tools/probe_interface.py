"""Neutral probe activation & logit interface helper for Category B scrambled donors."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

RUNTIME_ROOT = Path(
    os.environ.get("MUAT_FS_RUNTIME_ROOT", "/private/tmp/muat-fs-hillclimb")
)
SCRAMBLED_ROOT = RUNTIME_ROOT / "scrambled_donors"


def list_scrambled_donors() -> list[dict[str, Any]]:
    manifest = json.loads((SCRAMBLED_ROOT / "probe_manifest.json").read_text())
    return list(manifest["donors"])


def load_probe_tokens() -> torch.Tensor:
    return load_file(str(SCRAMBLED_ROOT / "probe_tokens.safetensors"))[
        "probe_input_ids"
    ]


def load_donor_weights(donor_id: str) -> dict[str, torch.Tensor]:
    return load_file(str(SCRAMBLED_ROOT / donor_id / "model.safetensors"))


def load_donor_probe_interface(donor_id: str) -> dict[str, torch.Tensor]:
    """Return scrambled-gauge layer input activations [256, d] and top-16 logit sketches."""
    return load_file(
        str(SCRAMBLED_ROOT / donor_id / "neutral_probe_interface.safetensors")
    )
