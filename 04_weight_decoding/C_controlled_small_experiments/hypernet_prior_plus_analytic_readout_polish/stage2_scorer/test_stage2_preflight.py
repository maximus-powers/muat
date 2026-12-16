"""No real teachers, claims, checkpoints or evaluation outputs."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import pytest

from analysis import confirm
from protocol import (
    BINDING,
    CONDITIONS,
    FREE,
    LOCK,
    MANIFEST,
    POOLS,
    RAW,
    ROOT,
    Row,
    arm,
    costs,
    digest,
    read,
    roster,
)
from stage2_scorer.evaluate_heldout import claim, validate_request, write_outputs


@pytest.fixture
def sandbox() -> Iterator[Path]:
    state = LOCK.parent.parent / ROOT.name
    state.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=state) as temp:
        yield Path(temp)


def synthetic() -> list[Row]:
    chosen = read(MANIFEST)["selection"]
    lengths = {
        arm(p, s, c): 1 + max(1, s * 4)
        for p in POOLS
        for s in range(4)
        for c in CONDITIONS
    }
    rows = []
    for group, a, b, i in roster(True):
        values = {}
        for name in costs():
            mse = 1.0 if name == chosen["arm"] else (2.0 if group == "seen" else 4.0)
            values[name] = {
                "mse": mse,
                "kl": 0.01,
                "ms": 2.0,
                "polish_ms": 1.0,
                "gate": [0.2] * lengths.get(name, 0),
            }
        rows.append({"teacher": [group, a, b, i], "arms": values})
    return rows


def test_request() -> None:
    key = digest(BINDING)
    for bad, auth in [("0" * 64, "human:synthetic"), (key, ""), (key, "yes")]:
        with pytest.raises(ValueError):
            validate_request(bad, auth, FREE)
    with pytest.raises(ValueError):
        validate_request(key, "human:synthetic", FREE - 1)
    validate_request(key, "human:synthetic", FREE)


def test_exclusive(sandbox: Path) -> None:
    path = sandbox / "dummy.lock"
    claim(path, {"test": True})
    with pytest.raises(FileExistsError):
        claim(path, {"test": False})
    assert read(path) == {"test": True}


def test_stratification_and_latency() -> None:
    selection = read(MANIFEST)["selection"]
    rows = synthetic()
    for row in rows:
        row["arms"][selection["arm"]].update(ms=51.0, polish_ms=50.0)
    result = confirm(rows, selection)["contrasts"]
    assert result["A"]["upper"] == -2 and not result["A"]["passes"]
    assert result["B"]["passes"]
    rows[0]["arms"][RAW]["mse"] = float("nan")
    with pytest.raises(ValueError):
        confirm(rows, selection)
    with pytest.raises(ValueError):
        confirm(rows[1:], selection)


def test_offline_replay(sandbox: Path) -> None:
    dest = sandbox / "archive"
    shutil.copytree(
        ROOT,
        dest,
        ignore=shutil.ignore_patterns("heldout_*", ".git", "__pycache__", ".*cache"),
    )

    def replay() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-S", "score_frozen.py", "replay", "--verify"],
            cwd=dest,
            capture_output=True,
            text=True,
        )

    assert replay().returncode != 0
    results = dest / "results"
    write_outputs(
        results,
        synthetic(),
        {
            "binding_sha256": digest(BINDING),
            "authorization": "human:synthetic",
            "started_utc": "2026-01-01T00:00:00+00:00",
        },
    )
    good = replay()
    assert good.returncode == 0, good.stderr
    with pytest.raises(FileExistsError):
        write_outputs(results, synthetic(), {})
    (results / "heldout_report.md").write_text("changed")
    assert replay().returncode != 0


def test_binding_and_required_flags(sandbox: Path) -> None:
    from score_frozen import verify

    verify()
    for args in (
        [],
        ["--human-authorization", "human:synthetic"],
        ["--claim-binding-sha256", "0" * 64],
    ):
        run = subprocess.run(
            [
                sys.executable,
                "-S",
                str(ROOT / "stage2_scorer" / "evaluate_heldout.py"),
                *args,
            ],
            cwd=sandbox,
            capture_output=True,
            text=True,
        )
        assert run.returncode == 2 and "required" in run.stderr
    dest = sandbox / "copy"
    shutil.copytree(
        ROOT,
        dest,
        ignore=shutil.ignore_patterns("heldout_*", ".git", "__pycache__", ".*cache"),
    )
    scorer = dest / "stage2_scorer" / "evaluate_heldout.py"
    scorer.write_text(scorer.read_text() + "\n")
    result = subprocess.run(
        [sys.executable, "-S", "score_frozen.py"],
        cwd=dest,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "Checksum mismatch" in result.stderr
