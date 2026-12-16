"""Verify source files, checkpoint snapshots, fitted factors and the scorer binding."""

from __future__ import annotations

import json
from hashlib import file_digest
from pathlib import Path
from typing import Any

from protocol import CLAIM, PINS, ROOT, STATE, commitments

STAGE = ROOT / "stage2_scorer"
SCORER = STAGE / "evaluate_heldout.py"
BINDING = STAGE / "scorer_binding.json"
MANIFEST = ROOT / "results/manifest.json"
REPO = ROOT.parents[2]
HUB = Path("/vol/hf_cache/hub")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def binding() -> dict[str, Any]:
    return {
        "manifest": sha(MANIFEST),
        "scorer": sha(SCORER),
        "initializer": sha(STAGE / "__init__.py"),
        "retries": 0,
        "items": 256,
        "A": {"cap": 1.01, "comparison": "selected native minus cyclic on SmolLM2"},
        "B": {
            "cap": 1.005,
            "comparison": "mean of gated minus base over both families",
        },
        "adjustment": "Bonferroni over two one-sided clustered paired tests",
    }


def check_files(base: Path, expected: dict[str, str]) -> None:
    for relative, digest in expected.items():
        if sha(base / relative) != digest:
            raise ValueError(f"Digest mismatch for {relative}")


def verify() -> dict[str, Any]:
    if CLAIM.exists() or (STATE / "paired.safetensors").exists():
        raise PermissionError("Attempt consumed")
    if json.loads(BINDING.read_text()) != binding():
        raise ValueError("Scorer binding mismatch")
    manifest: dict[str, Any] = json.loads(MANIFEST.read_text())
    if manifest["splits"] != commitments() or manifest["models"] != PINS:
        raise ValueError("Inputs changed")
    for key, base in (("sources", REPO), ("artifacts", STATE), ("snapshots", HUB)):
        check_files(base, manifest[key])
    return manifest
