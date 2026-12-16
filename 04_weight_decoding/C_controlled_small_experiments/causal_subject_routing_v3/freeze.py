"""Bind the complete study source inventory and development evidence to one digest."""

import json
import os
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from protocol_v3 import (
    ARMS,
    HERE,
    RESULTS,
    RHOS,
    ROUTES,
    history,
    previous,
    select,
    sha,
    study_version,
    write,
)
from stats_v3 import BINARY, CONTRASTS, DRAWS, SEED

MANIFEST = RESULTS / "dev_4c_freeze_manifest.json"
RECEIPT = RESULTS / "unseal_4c_start_receipt.json"
GRID = RESULTS / "dev_4c_grid_results.json"
PROFILE = RESULTS / "dev_4c_sensitivity_profile.json"


def inventory(root: Path) -> dict:
    """Catch additions as well as removals and changes, including nested tests."""
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts or not path.is_file():
            continue
        if str(relative) in {
            "README.md",
            "SHA256SUMS",
            "results/" + MANIFEST.name,
            "results/" + RECEIPT.name,
        } or str(relative).startswith("results/eval_"):
            continue
        files[str(relative)] = sha(path)
    return files


def environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "device": "cpu",
        "threads": 4,
        "dependencies": {
            p: version(p)
            for p in ("numpy", "torch", "tokenizers", "safetensors", "transformers")
        },
    }


def build() -> dict:
    pins = history()
    prior = previous()
    files = inventory(HERE)
    grid = json.loads(GRID.read_text())
    profile = json.loads(PROFILE.read_text())
    if grid["historical_inputs"] != pins or any(
        files.get(k) != v for k, v in grid["development_code"].items()
    ):
        raise ValueError("Development sources changed")
    for data in (profile, grid):
        if (
            data["evaluation_subjects_opened"] is not False
            or data["models"].keys() != prior["models"].keys()
        ):
            raise ValueError("Unexpected development scope")
    models = {}
    for repo, spec in prior["models"].items():
        data = grid["models"][repo]
        winner = select(data["grid"], data["base_dev_anchor_ppl"])
        chosen = data["selected"]
        if winner != data["grid"][chosen["grid_index"]] or (
            chosen["EarlyMidRoute"],
            chosen["rho"],
            chosen["lambda"],
            chosen["feasible"],
        ) != (winner["route"], winner["rho"], winner["lambda"], winner["feasible"]):
            raise ValueError("Wrong selection")
        models[repo] = {
            **chosen,
            "revision": spec["revision"],
            "sha256": spec["sha256"],
            "ridge_multiplier": spec["editing"]["fixed"]["ridge"],
            "ridge": data["ridge"],
        }
    return {
        "study_version": study_version,
        "evaluation_subjects_opened": False,
        "evaluation_anchors_opened": False,
        "evaluation_controls_opened": False,
        "infeasible_under_predeclared_gates": any(
            not m["feasible"] for m in models.values()
        ),
        "files": files,
        "historical_inputs": pins,
        "environment": environment(),
        "models": models,
        "arms": ARMS,
        "candidates": ROUTES,
        "rho_grid": RHOS,
        "selection": "Bounded only. LOEO >= 0.50, PPL <= 1.20 x Base, each intrusion <= 0.10, preservation >= 0.85. Prefer more paraphrase flips, then joint paraphrase flips, LOEO, sensitivity, then minimize PPL and first block. Fallback under PPL bound maximizes LOEO then flips. First complete tie wins.",
        "damping": "Frozen 0.5.0 development beta. Alternate beta on selected bounded route is diagnostic only.",
        "weight_cap": 0.25,
        "covariance_windows": 1024,
        "covariance_tokens": 11520,
        "prefixes": prior["settings"]["prefixes"],
        "optimization": prior["settings"]["subject_optimization"],
        "activation_budget": "rho times mean Base subject MLP norm over prefixes. Direct matches it. Bounded projects every step. Uncapped omits projection.",
        "external_reference": prior["edit_arms"][-1],
        "statistics": {
            "primary_size": 32,
            "separate_sizes": [8, 16, 32],
            "contrasts": CONTRASTS,
            "draws": DRAWS,
            "seed_plus_batch_size": SEED,
            "mcnemar_only": BINARY,
            "sampling": "Paired subjects with both paraphrases. Independent paired anchor windows. Percentile 95% intervals.",
        },
    }


def verify(path: Path, expected: str) -> dict:
    if not __debug__ or sha(path) != expected:
        raise ValueError("Require enabled assertions and the approved manifest digest")
    manifest = json.loads(path.read_text())
    if manifest["evaluation_subjects_opened"] is not False or (
        manifest["files"] != inventory(path.parents[1])
        or manifest["historical_inputs"] != history()
        or manifest["environment"] != environment()
    ):
        raise ValueError("Freeze mismatch")
    return manifest


def authorize(confirmed: bool, expected: str, path: Path = MANIFEST) -> dict:
    if not confirmed:
        raise PermissionError("Explicit unseal confirmation required")
    manifest = verify(path, expected)
    result_dir = path.parent
    if any(result_dir.glob("eval_*")):
        raise FileExistsError("Prior evaluation output")
    fd = os.open(result_dir / RECEIPT.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(
            {"manifest_sha256": expected, "started_utc": datetime.now(UTC).isoformat()},
            stream,
        )
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return manifest


if __name__ == "__main__":
    if RECEIPT.exists() or any(RESULTS.glob("eval_*")):
        raise RuntimeError("Cannot freeze after unsealing")
    write(MANIFEST, build())
    print(sha(MANIFEST))
