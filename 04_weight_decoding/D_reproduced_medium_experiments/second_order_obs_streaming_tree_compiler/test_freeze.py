from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from analysis import report
from common import BIND, HERE, KEY, RESULTS, Record, canonical, digest, read
from panel import banks_open, manifest
from score_frozen import eligible, authorization, exported, identity, replay, verify


def test_auth() -> None:
    for value in (
        "",
        "human:00000000-0000-0000-0000-000000000000",
        "human:no",
        "machine:" + str(uuid4()),
    ):
        with pytest.raises(ValueError):
            authorization(value)
    for value in ("in-ab12", "in-A123d:4-18"):
        identity({"input": value, "task": "ta-ABC", "call": "fc-10"})
    for value in ("in-", "in-abc:1-", "in-a:3-4/", "in-abc\n"):
        with pytest.raises(ValueError):
            identity({"input": value, "task": "ta-ABC", "call": "fc-10"})


def test_certificate() -> None:
    banks = banks_open()
    # Synthetic fingerprints only, no call to the private generator.
    manifest(banks | {"G_heldout": ("§" * 17,), "X_heldout": ("~" * 17,)})
    with pytest.raises(ValueError):
        manifest(banks | {"G_heldout": banks["P_fit"], "X_heldout": ("~" * 17,)})


def test_replay(tmp_path: Path) -> None:
    verify()
    study = tmp_path / "copy"
    shutil.copytree(
        HERE, study, ignore=shutil.ignore_patterns(".git", ".*cache", "__pycache__")
    )

    def run(*argv: str) -> str:
        return subprocess.check_output(
            [sys.executable, "-S", "score_frozen.py", *argv], text=True, cwd=study
        ).strip()

    assert run() == "Development freeze verified. Stage 2 remains sealed."
    print(run())
    human = "human:" + str(uuid4())
    record = {
        "key": KEY,
        "binding": digest(BIND),
        "task": "ta-abc",
        "call": "fc-test",
        "input": "in-Test:3-21",
        "human": human,
    }
    labels = list(range(4)) * 8
    base = {
        "labels": labels,
        "choice_logits": [[1, 0, 0, 0]] * 32,
        "correct": [1, 0, 0, 0] * 8,
        "unique_fourgrams": [150] * 8,
        "ppl": 5.0,
    }
    right = base | {
        "correct": [1] * 32,
        "choice_logits": [[int(i == j) for j in range(4)] for i in labels],
    }
    data: Record = {
        "base": base,
        "modes": {
            m: {a: right for a in eligible(m)}
            for m, arms in read(RESULTS / "summary.json").items()
        },
    }
    stats = report(data)
    path = tmp_path / "synthetic.json"
    path.write_text(canonical(exported(data, stats, record)))
    answer = run("--replay", str(path), "--human-authorization", human)
    print(answer)
    assert answer == "Held-out replay verified."
    with pytest.raises(ValueError):
        replay(path, "human:" + str(uuid4()))
    stats["A"]["causal_error_stream"]["passes"] = False
    path.write_text(canonical(exported(data, stats, record)))
    with pytest.raises(ValueError, match="Decision"):
        replay(path, human)
    (study / "analysis.py").write_text("# changed\n")
    with pytest.raises(subprocess.CalledProcessError):
        run()


def test_matched() -> None:
    data = read(RESULTS / "validation.json")
    assert 0 < data["peak_bytes"] < 2_000_000_000
    for rows in data["modes"].values():
        tree = rows["process_verified_tree"]
        assert len(tree["trace"]) == 16
        assert all(item["ratio"] <= 1.007 for item in tree["path"])
        assert (
            tree["flops"]
            == rows["matched_flop_multi_sweep_s1"]["flops"]
            == rows["matched_flop_best_of_b_s1"]["flops"]
            > 0
        )
