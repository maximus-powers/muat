"""Authenticate complete upstream exports and run their portable offline verifiers."""

import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ._export_pins import (
    BLUEPRINT,
    CONES,
    EXPANSION,
    EXPORTS,
    FUSED,
    FUSION,
    HUB,
    OBS,
    SYNTHESIS,
    TIKHONOV,
    TRUST,
    VOCABULARY,
    WILD_ATLAS,
)
from .comparisons import ATLAS, authenticate, verify_vocabulary_recovery
from .releases import RELEASES
from .replay import TOOL, Record, check, digest, read

# Study 42 bound these helpers before the atlas transport changed.
# Source revision 04e7abc7eea96d66502be94ee839727fe3c32be9.
ATLAS_HELPERS = {
    "custody.py": "72ee6cec8124092feed26589a5fb9edabbbadc55a491506a0dc012634ad77799",
    "runtime.py": "59029edae400bcba408b6982a5f06319e280bfa3f52adc840fb3c1f6ea7c93f5",
}


@contextmanager
def export_tree(root: Path, *, tikhonov: bool = False) -> Iterator[Path]:
    """Keep current packages and sibling dependencies separate from legacy releases."""
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", ".*")
    with TemporaryDirectory() as tmp:
        repo = Path(tmp)
        for package in RELEASES:
            for name in ("src", "configs", "tests"):
                source = package / name
                shutil.copytree(root / source, repo / source, ignore=ignore)
        # The blueprint imports the frozen vocabulary study's pilot package.
        # The current atlas also hashes the shrinkage study's compare.py.
        studies = (ATLAS, HUB, WILD_ATLAS, TIKHONOV) if tikhonov else (ATLAS, *EXPORTS)
        for path in studies:
            shutil.copytree(root / path, repo / path, ignore=ignore)
            authenticate(repo, path)
        if tikhonov:
            for name, pin in ATLAS_HELPERS.items():
                source = root / TOOL / "fixtures/wild-hub-10k" / (name + ".txt")
                check(digest(source), pin, name)
                shutil.copyfile(source, repo / WILD_ATLAS / name)
        yield repo


def verify_export(folder: Path, path: Path) -> Record:
    """Check the independent payload and sidecar pins before calling the scorer."""
    pin = EXPORTS[path]
    check(digest(folder / pin.payload), pin.sha256, pin.payload)
    integrity = {"inventory": pin.inventory, pin.payload: pin.sha256}
    if pin.anchor:
        name, expected = pin.anchor
        check((folder / name).read_text(encoding="ascii"), expected + "\n", name)
        integrity[name] = expected
    args = [sys.executable, "-B", "-E", "-S", "score_frozen.py"]
    if path in (FUSION, SYNTHESIS, EXPANSION, TRUST):
        args.extend(["--claim-commitment", pin.sha256])
    proc = subprocess.run(args, cwd=folder, capture_output=True, text=True, check=False)
    if proc.returncode:
        raise ValueError(f"{path.name} replay failed: {proc.stderr.strip()}")
    check(proc.stdout, "Held-out replay verified.\n", path.name)
    data = read(folder / pin.payload)
    result: Record = {"status": "scored", "integrity": integrity}
    if path == VOCABULARY:
        result["recovery"] = verify_vocabulary_recovery(folder, data)
    result["summary"] = summarize(folder, path, data)
    return result


def summarize(folder: Path, path: Path, data: Record) -> Record:
    if path in (WILD_ATLAS, TIKHONOV):
        return read(folder / "heldout/heldout_summary.json")
    if path in (VOCABULARY, BLUEPRINT):
        guards = read(folder / "dev_freeze_manifest.json")["guards"]
        return {
            "checkpoints": len(data["checkpoints"]),
            "retention": {
                arm: {
                    "calibration": guards[arm]["guard_pass"],
                    **data["G_heldout"][arm],
                }
                if path == VOCABULARY
                else row
                for arm, row in data["retention"].items()
            },
        }
    if path == FUSED:
        bounds = [
            task["lower_99"] for row in data["paired"].values() for task in row.values()
        ]
        return {
            "arms": len(data["scores"]),
            "comparisons": len(bounds),
            "positive_lower_99": sum(x > 0 for x in bounds),
        }
    if path == HUB:
        return {
            key: data[key]
            for key in (
                "donors",
                "n_reserved_measured",
                "n_infra_failures",
                "screen",
                "report",
            )
        }
    if path == CONES:
        return {
            "decisions": data["decisions"],
            "scores": {
                arm: {task: row["score"] for task, row in scores.items()}
                for arm, scores in data["scores"].items()
            },
        }
    if path in (FUSION, SYNTHESIS, EXPANSION, TRUST, OBS):
        return {
            name: {key: row[key] for key in ("scores", "veto") if key in row}
            for name, row in data["arms"].items()
        }
    body = data["body"]
    return {
        "paired": body["paired"],
        "correct": {arm: sum(row["outcomes"]) for arm, row in body["outputs"].items()},
        "items": len(body["outputs"]["stock"]["outcomes"]),
    }


def replay_exports(root: Path) -> dict[Path, Record]:
    with export_tree(root) as repo:
        results = {
            path: verify_export(repo / path, path)
            for path in EXPORTS
            if path != TIKHONOV
        }
    with export_tree(root, tikhonov=True) as repo:
        results[TIKHONOV] = verify_export(repo / TIKHONOV, TIKHONOV)
    return results
