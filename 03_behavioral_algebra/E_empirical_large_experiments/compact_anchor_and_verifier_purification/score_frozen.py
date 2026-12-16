"""Read-only development preflight. Never requests sealed inputs."""

import json
import re
from pathlib import Path

from contrasts import PLAN
from problems import COUNTS
from resources import CLAIM, HERE, PINS, STATE, digest, disk

MANIFEST = HERE / "results/dev_freeze_manifest.json"
SCORER = HERE / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"
PROGRAM = SCORER / "evaluate_heldout.py"


def check_files(root: Path, entries: dict[str, str]) -> None:
    for name, expected in entries.items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root.resolve())
            or not path.is_file()
            or digest(path) != expected
        ):
            raise ValueError(f"Integrity failure: {name}")


def check_sums(path: Path) -> None:
    entries = {}
    for line in path.read_text().splitlines():
        expected, name = line.split("  ", 1)
        entries[name] = expected
    if not entries:
        raise ValueError("Empty checksums")
    check_files(HERE, entries)


def require_controls(names: set[str]) -> None:
    controls = {
        "unfiltered_self_distillation",
        "matched_lora_rft",
        "orbit_and_verifier_clamped_compile",
    }
    for donor in ("coder", "math"):
        for receiver in ("small", "tiny"):
            controls.add(f"target_{receiver}_{donor}_pure_scale_delta_transport")
        controls.add(f"merged_small_{donor}_pure_scale_delta_transport")
    if controls - names:
        raise ValueError(f"Missing controls: {sorted(controls - names)}")


def preflight() -> None:
    if CLAIM.exists() or (STATE / "final").exists():
        raise PermissionError("Stage 2 claim or output exists")
    check_integrity()


def check_integrity() -> None:
    disk()
    check_sums(HERE / "SHA256SUMS")
    check_sums(SCORER / "SHA256SUMS_STAGE2")
    record = json.loads(MANIFEST.read_text())
    binding = json.loads(BINDING.read_text())
    if binding != {
        "manifest": digest(MANIFEST),
        "program": digest(PROGRAM),
        "claim": str(CLAIM),
        "plan": PLAN,
    }:
        raise ValueError("Binding mismatch")
    if record["pins"] != {k: list(v) for k, v in PINS.items()} or not all(
        re.fullmatch("[a-f0-9]{40}", v[1]) for v in PINS.values()
    ):
        raise ValueError("Invalid pins")
    if (
        record["counts"] != COUNTS
        or record["plan"] != PLAN
        or record["heldout_access"] != 0
    ):
        raise ValueError("Invalid development protocol")
    check_files(HERE, record["sources"])
    check_files(STATE, record["artifacts"])
    results = json.loads((HERE / "results/validation.json").read_text())
    require_controls(set(results["metrics"]))
    if (
        record["branch_checks"] != 1024
        or record["accepted"] != 256
        or min(results["predictions"]["small"]["counts"]) == 0
        or results["items"] != 192
        or results["orbits"] != 48
        or any(not 0 < m["ppl_ratio"] <= 1.01 for m in results["native"].values())
    ):
        raise ValueError("Validation gate failed")


if __name__ == "__main__":
    preflight()
    print("Development freeze verified. Stage 2 remains sealed.")
