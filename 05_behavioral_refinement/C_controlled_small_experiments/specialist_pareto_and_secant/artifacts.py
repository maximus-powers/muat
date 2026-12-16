"""Bind sources and external tensor states to a development receipt."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .tasks import ROOT

STATE = Path("/vol/refinement_state/specialist_pareto_and_secant")
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
DIGEST = MANIFEST.with_suffix(".sha256")
START = RESULTS / "unseal_start_receipt.json"
SUMMARY = RESULTS / "heldout_summary.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources() -> dict[str, str]:
    return {
        str(p.relative_to(ROOT)): digest(p)
        for p in sorted([*ROOT.glob("*.py"), ROOT / "configs/study_config.json"])
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("x") as out:
        out.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def save(name: str, models: Mapping[str, nn.Module]) -> str:
    STATE.mkdir(exist_ok=True, parents=True)
    path = STATE / (name + ".pt")
    torch.save({key: model.state_dict() for key, model in models.items()}, path)
    return digest(path)


def load(name: str, models: Mapping[str, nn.Module], hashes: dict[str, str]) -> None:
    path = STATE / (name + ".pt")
    if digest(path) != hashes[name]:
        raise ValueError("Checkpoint mismatch")
    weights = torch.load(path, weights_only=True, map_location="cpu")
    if weights.keys() != models.keys():
        raise ValueError("Unexpected checkpoint members")
    for key, model in models.items():
        model.load_state_dict(weights[key])
        model.cuda().eval().requires_grad_(False)


def environment() -> dict[str, str]:
    from importlib.metadata import version

    import behavioral_refinement

    from .tasks import CFG

    package = Path(behavioral_refinement.__file__).parent
    if version("behavioral-refinement") != CFG["package"]:
        raise ValueError("Unexpected package version")
    return {
        "package": version("behavioral-refinement"),
        "package_hash": hashlib.sha256(
            "".join(digest(p) for p in sorted(package.glob("*.py"))).encode()
        ).hexdigest(),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
    }
