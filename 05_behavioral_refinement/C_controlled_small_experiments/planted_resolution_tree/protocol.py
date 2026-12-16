"""Content binding for a one-time evaluation of frozen decoders."""

import hashlib
import json
from pathlib import Path
from typing import Any

import behavioral_refinement as br
import torch
from torch import nn

from .dataset import CONFIG, RESULTS, ROOT, STATE

MANIFEST = RESULTS / "dev_freeze_manifest.json"
DIGEST = MANIFEST.with_suffix(".sha256")
RECEIPT = RESULTS / "unseal_start_receipt.json"
SUMMARY = RESULTS / "heldout_summary.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources() -> dict[str, str]:
    if br.__version__ != CONFIG["package"]:
        raise ValueError("Unexpected refinement package")
    paths = [*ROOT.glob("*.py"), ROOT / "configs/study_config.json"]
    return {
        **{str(p.relative_to(ROOT)): digest(p) for p in paths},
        **{
            "behavioral_refinement/" + p.name: digest(p)
            for p in Path(br.__file__).parent.glob("*.py")
        },
    }


def save(name: str, module: nn.Module) -> str:
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE / (name + ".pt")
    torch.save(module.state_dict(), path)
    return digest(path)


def restore(name: str, module: nn.Module, records: dict[str, str]) -> None:
    path = STATE / (name + ".pt")
    if digest(path) != records[name]:
        raise ValueError("Checkpoint digest mismatch")
    module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    module.eval()


def write_json(path: Path, obj: dict[str, Any]) -> None:
    content = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with path.open("x") as f:
        f.write(content)


def sealed() -> None:
    if RECEIPT.exists() or SUMMARY.exists():
        raise FileExistsError("Scoring has already started")


def verify(expected: str) -> dict[str, Any]:
    sealed()
    if digest(MANIFEST) != expected or DIGEST.read_text().split()[0] != expected:
        raise ValueError("Expected a matching preregistration digest")
    manifest: dict[str, Any] = json.loads(MANIFEST.read_text())
    if (
        manifest["source_sha256"] != sources()
        or manifest["config"] != CONFIG
        or manifest["torch"] != torch.__version__
    ):
        raise ValueError("Frozen implementation or runtime changed")
    for key, value in manifest["checkpoint_sha256"].items():
        if digest(STATE / (key + ".pt")) != value:
            raise ValueError("Changed checkpoint")
    return manifest
