"""Rehearse portable replay in an isolated tree containing only the mounted files."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from runtime import mounts
from score_frozen import EXPORT_FILES, digest, emit, export, read, verify

Row = dict[str, Any]


def copy_mounts(root: Path, tmp: Path) -> Path:
    for source, destination in mounts(root).items():
        path = tmp / destination.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
    repo = tmp / "opt/repo"
    study = repo / root.relative_to(root.parents[2])
    return study


def synthetic_export(study: Path, directory: Path) -> None:
    repo = study.parents[2]
    # All fixture identities and measurements are fabricated. No Hub calls.
    roster = read(study / "manifest.json")
    rows = []
    for i, r in enumerate(r for r in roster if r["stage"] == 2):
        r.update(repo=f"fixture/donor{i}", revision=f"{i:040x}")
        item: Row = {
            "repo": r["repo"],
            "revision": r["revision"],
            "status": "excluded",
        }
        if i < 100:
            item.update(
                status="measured",
                chat_template=True,
                chat_template_status="native_chat_template",
                fingerprint=[(1, 0, 0, -1)] * 256,
                quarantine=False,
                clean={"verbatim": [-1.0] * 5, "twin": [-1.0] * 5},
                forensics={"gap": 0.0},
            )
        rows.append(item)
    manifest = study / "manifest.json"
    manifest.write_text(json.dumps(roster))
    freeze = study / "dev_freeze_manifest.json"
    record = read(freeze)
    record["files"][str(manifest.relative_to(repo))] = digest(manifest)
    emit(freeze, record)
    scorer = study / "scorer_binding.json"
    emit(scorer, dict(read(scorer), development_sha256=digest(freeze)))
    claim = {
        "binding": digest(scorer),
        "owner": "in-abc:123-0",
        "call_id": "fc-synthetic",
        "authorization": "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    }
    charts = read(study / "results/development.json")["charts"]
    n = 96
    for chart in charts.values():
        chart["recall"] = 1.0
        for pair in chart["pairs"].values():
            pair.update(
                grid=[[10**12 * int(i == j) for i in range(n)] for j in range(n)],
                assignment=list(range(n)),
                hits=[[1] * n] * 2,
                unique=True,
                min_gap=2.0,
                correct=n,
            )
    lock = directory.parent / "lock.json"
    emit(lock, claim)
    export(study, directory, claim, rows, charts, lock=lock)


def check(root: Path) -> None:
    verify(root)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        study = copy_mounts(root, tmp)
        env = {
            k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")
        }
        cmd = [sys.executable, "-S", "score_frozen.py"]
        subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "import score_frozen,analyze,barrier,reserved",
            ],
            cwd=study,
            env=env,
            check=True,
        )
        if (
            subprocess.check_output(cmd, cwd=study, env=env, text=True).strip()
            != "Development freeze verified. Stage 2 remains sealed."
        ):
            raise ValueError("binding")
        print("Development freeze verified. Stage 2 remains sealed.")
        directory = tmp / "synthetic"
        synthetic_export(study, directory)
        if {p.name for p in directory.iterdir()} != set(EXPORT_FILES):
            raise ValueError("filenames")
        result = subprocess.check_output(
            [
                *cmd,
                "--replay",
                str(directory),
                "--commitment",
                read(directory / "heldout_receipt.json")["claim_commitment_sha256"],
            ],
            cwd=study,
            env=env,
            text=True,
        )
        if result.strip() != "Held-out replay verified.":
            raise ValueError("replay")
        print(result.strip())


if __name__ == "__main__":
    check(Path(__file__).resolve().parent)
