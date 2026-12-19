"""Replay the circuit studies from authenticated files in private directories."""

import gzip
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ._circuit_pins import ATOMIC, CIRCUITS, PLACEMENT, SHOOTOUT
from .releases import LIBRARIES, circuit_release_tree
from .replay import Record, check, digest, entries, read


def stage_pinned(root: Path, path: Path, target: Path, pins: dict[str, str]) -> None:
    """Copy only pinned inputs, verifying the copies before parsing or execution."""
    source = root.resolve() / path

    def copy(name: str, expected: str) -> None:
        original = source / name
        if original.is_symlink() or original.resolve() != original.absolute():
            raise ValueError(f"Linked input: {name}")
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, dest)
        check(digest(dest), expected, name)

    for name, pin in pins.items():
        copy(name, pin)
    for name in pins:
        if name.endswith("SHA256SUMS"):
            for pin, relative in entries(target / name):
                copy(relative, pin)


def stage(root: Path, path: Path, target: Path) -> None:
    stage_pinned(root, path, target, CIRCUITS[path])
    if path == SHOOTOUT:
        # Preserve the scorer's exact export inventory even when staging a subset.
        check(
            sorted(p.name for p in (root / path / "heldout").iterdir()),
            ["claim.json", "commitment.sha256", "scores.json"],
            "shootout export",
        )
    if path == ATOMIC:
        with circuit_release_tree(root) as repo:
            files = {
                file.relative_to(repo).as_posix(): digest(file)
                for package in set(LIBRARIES.values())
                for file in (repo / package / "src").rglob("*.py")
            }
        check(files, read(target / "packages.json"), "circuit workspace")
    if path == PLACEMENT:
        export = target / "heldout.json"
        with gzip.open(target / "heldout.json.gz") as src, export.open("xb") as out:
            shutil.copyfileobj(src, out)
        check(
            digest(export) + "\n",
            (target / "heldout.sha256").read_text(),
            "heldout.json",
        )


def score(folder: Path, *args: str) -> list[str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-E", "-S", "score_frozen.py", *args],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode:
        raise ValueError(f"Frozen replay failed: {proc.stderr.strip()}")
    return proc.stdout.splitlines()


def atomic_summary(folder: Path) -> Record:
    receipt = read(folder / "heldout_receipt.json")
    witness = read(folder / "heldout_retention_witness.json")
    commitment = (folder / "heldout_commitment.sha256").read_text()
    check(commitment, digest(folder / "heldout_receipt.json"), "atomic commitment")
    check(witness["heldout_receipt_sha256"], commitment, "retention receipt")
    check(witness["transcript_sha256"], receipt["transcripts_sha256"], "transcripts")
    check(
        score(folder),
        ["Development freeze verified. Stage 2 remains sealed."],
        "freeze",
    )
    analysis, status = score(folder, "heldout_receipt.json", commitment)
    check(status, "Held-out replay verified.", "atomic scorer")
    return {
        "primary": json.loads(analysis)["primary"],
        "finalists": len(witness["finalists"]),
        "outcomes": sum(
            len(row["scores"])
            for job, row in receipt["outcomes"].items()
            if not job.endswith("/guard")
        ),
    }


def placement_summary(folder: Path) -> Record:
    rows = read(folder / "heldout.json")["results"]
    retention = [r["payload"] for r in rows if r["worker"].endswith("/retention")]
    return {
        "conditions": len(retention),
        "natural_stops": sum(row["eos_count"] for row in retention),
        "outcomes": sum(
            len(r["payload"]["scores"])
            for r in rows
            if not r["worker"].endswith("/retention")
        ),
        "commitment": (folder / "heldout.sha256").read_text().strip(),
    }


def shootout_summary(folder: Path) -> Record:
    recovery = read(folder / "recovery_receipt.json")
    check(
        recovery["original_claim_sha256"],
        digest(folder / "heldout/claim.json"),
        "claim",
    )
    check(
        recovery["recovery_binding_sha256"],
        digest(folder / "stage2_recovery/recovery_binding.json"),
        "recovery",
    )
    check(
        recovery["heldout_commitment"] + "\n",
        (folder / "heldout/commitment.sha256").read_text(),
        "commitment",
    )
    correct: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    for worker, tasks in read(folder / "heldout/scores.json").items():
        arm, group = worker.split("/")
        if group == "retention":
            continue
        for items in tasks.values():
            totals[arm] += len(items)
            # EvalPlus requires both passes. Hard has a single test status.
            correct[arm] += sum(
                int(all(s == "pass" for s in value))
                if group in ("plus", "hard")
                else value
                for value in items.values()
            )
    return {
        "checkpoints": len(totals),
        "outcomes": totals.total(),
        "correct": dict(correct),
    }


def replay_circuits(root: Path) -> dict[Path, Record]:
    results = {}
    for path, pins in CIRCUITS.items():
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stage(root, path, folder)
            if path == ATOMIC:
                summary = atomic_summary(folder)
            else:
                check(score(folder), ["Held-out replay verified."], path.name)
                summary = (
                    placement_summary(folder)
                    if path == PLACEMENT
                    else shootout_summary(folder)
                )
            results[path] = {"status": "scored", "integrity": pins, "summary": summary}
    return results
