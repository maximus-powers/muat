"""Read-only development and scorer integrity checks."""

import hashlib
import json
from pathlib import Path

from benchmark import anchors, commitment, development
from runtime import CLAIM, HERE, MODELS, STATE, digest, reserve

STAGE = HERE / "stage2_scorer"
MANIFEST = HERE / "results" / "dev_freeze_manifest.json"
BINDING = STAGE / "scorer_binding.json"
SCORER = STAGE / "evaluate_heldout.py"


def checks(path: Path) -> None:
    for line in path.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(path.parent / name) != expected:
            raise ValueError(f"Checksum mismatch for {name}")


def verify() -> None:
    if CLAIM.exists() or CLAIM.is_symlink() or (STATE / "stage2").exists():
        raise RuntimeError("Stage 2 is no longer sealed")
    reserve()
    checks(HERE / "SHA256SUMS")
    checks(STAGE / "SHA256SUMS_STAGE2")
    manifest = json.loads(MANIFEST.read_text())
    binding = json.loads(BINDING.read_text())
    if binding != {
        "manifest": digest(MANIFEST),
        "scorer": digest(SCORER),
        "claim": str(CLAIM),
    }:
        raise ValueError("Scorer binding mismatch")
    if manifest["split"] != commitment() or manifest["models"] != {
        k: list(v) for k, v in MODELS.items()
    }:
        raise ValueError("Split or checkpoint mismatch")
    if manifest["phase"] != "development" or manifest["heldout_rendered"] != 0:
        raise ValueError("Invalid study phase")
    inputs = hashlib.sha256(json.dumps([development(), anchors()]).encode()).hexdigest()
    if inputs != manifest["development_inputs"]:
        raise ValueError("Development generator mismatch")
    for name, expected in manifest["local"].items():
        if digest(STATE / name) != expected:
            raise ValueError(f"Local data mismatch for {name}")
    for name, expected in manifest["sources"].items():
        if digest(HERE / name) != expected:
            raise ValueError(f"Source mismatch for {name}")


if __name__ == "__main__":
    verify()
    print("Development freeze verified. Stage 2 remains sealed.")
