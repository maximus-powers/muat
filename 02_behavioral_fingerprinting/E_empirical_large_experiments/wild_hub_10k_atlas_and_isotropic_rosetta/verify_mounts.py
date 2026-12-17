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
from score_frozen import digest, emit, export, read, verify

Row = dict[str, Any]


def check(root: Path) -> None:
    binding = verify(root)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        for source, destination in mounts(root).items():
            path = tmp / destination.lstrip("/")
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
        repo = tmp / "opt/repo"
        study = repo / root.relative_to(root.parents[2])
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
            != binding
        ):
            raise ValueError("binding")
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
            "authorization": "human:12345678-1234-1234-1234-123456789abc",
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
        directory = tmp / "synthetic"
        export(study, directory, claim, rows, charts)
        if {p.name for p in directory.iterdir()} != {
            "heldout_receipt.json",
            "heldout_vectors.json",
            "heldout_summary.json",
        }:
            raise ValueError("filenames")
        subprocess.run(
            [*cmd, "--replay", str(directory)],
            cwd=study,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        print("Mounted imports, open binding and synthetic replay passed")


if __name__ == "__main__":
    check(Path(__file__).resolve().parent)
