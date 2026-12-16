"""Cold replay and invariance checks use open rows or local fakes only."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from atlas import sizes
from inference import trial
from pareto_lcb import gate, lower, router
from population import OPEN, assignments, generate
from quarantine import reject
from quotient import quotient
from score_frozen import BINDING, RESULT, ROOT, artifacts, read, replay, sha
from stage2_scorer.evaluate_heldout import authorize, reserve


@pytest.mark.parametrize(
    "bad",
    [
        (float("inf"), 0.0, 0.0, 0.0),
        (float("nan"), 0.0, 0.0, 0.0),
        (0.5, 0.5),
        (-0.1, 0.3, 0.3, 0.5),
        (0.1,) * 4,
    ],
)
def test_invalid(bad: tuple[float, ...]) -> None:
    assert reject([bad], ["text"]) == "invalid"


def test_probe_filter() -> None:
    p = (0.9, 0.05, 0.03, 0.02)
    rows = [p, p[::-1]]
    assert reject(rows, ["abcd" * 10] * 2) == "repeat"
    assert reject([p] * 2, ["a", "b"]) == "constant"
    assert reject([(0.25,) * 4] * 2, ["a", "b"]) == "uniform"
    assert not reject(rows, ["a", "b"])
    assert quotient([[p, p, p[::-1]], [p[::-1], p[::-1], p]], [0, 1, 2]) == [
        [0, 1],
        [2],
    ]


def test_probe_cluster_invariance() -> None:
    probe = generate(OPEN, "A", "probe")
    query = generate(OPEN, "A", "validation")
    fit = generate(OPEN, "A", "fit")
    assert len(set(probe.prompts + fit.prompts + query.prompts)) == 2160
    original = assignments([probe, fit, query])
    for s in (probe, fit, query):
        s.labels.reverse()
    assert assignments([probe, fit, query]) == original
    query.prompts.reverse()
    assert assignments([probe, query])[1] == original[2][::-1]


def test_gate_and_support() -> None:
    assert gate(2, {1: 1.0}, 0, 1) == {2: 1.0}
    assert gate(2, {1: 1.0}, 1, 1) == {1: 1.0}
    assert lower([[-1, 1]] * 10) == [-10, 10]
    v = read(RESULT / "validation_paired_vectors.json")
    for k in "AB":
        assert list(range(10, 31)) in v[k]["groups"]
        assert len(v[k]["groups"]) == 55
        for r in v[k]["routes"]:
            for model in r.values():
                w = model["weights"]
                assert 1 <= len(w) <= 5 and sum(w.values()) == 1
                assert len(model["candidate"]) <= 5
                if model["bound"] <= 0:
                    assert w == {str(model["vertex"]): 1.0}


def test_fold_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[set[int]] = []

    def track(panel: Any, labels: Any, ids: Any, train: list[int]) -> dict[int, float]:
        seen.append(set(train))
        return {0: 1.0}

    monkeypatch.setattr("pareto_lcb.fw", track)
    router(
        [[(0.4, 0.3, 0.2, 0.1)]] * 20,
        [0] * 20,
        [i // 2 for i in range(20)],
        list(range(20)),
        [0],
    )
    assert len(seen) == 6
    for i in range(0, 20, 2):
        assert sum(i not in row for row in seen) == 1
        assert all((i in row) == (i + 1 in row) for row in seen)


def test_bootstrap_reselects_oracle() -> None:
    rows = [
        [1] + [0] * 6 + [int(i < 360), int(i >= 360)] + [0] * 98 for i in range(720)
    ]
    out = trial(rows, "B")
    assert out["gain"] == 360
    assert out["lower"]["Best-Single-Donor"] < 360


def test_shape() -> None:
    counts = sizes()
    assert (len(counts), sum(counts[:12]), sum(counts[12:])) == (200, 128000, 32000)
    assert all(counts[:11] > counts[1:12])


def test_fail_closed(tmp_path: Path) -> None:
    class Taken:
        def put(self, key: str, value: Any, skip_if_exists: bool) -> bool:
            assert skip_if_exists
            return False

    with pytest.raises(ValueError):
        authorize("", "", sha(BINDING))
    with pytest.raises(PermissionError):
        authorize(sha(BINDING), "", sha(BINDING))
    with pytest.raises(FileExistsError):
        reserve(Taken(), tmp_path / "fake", {})
    assert not (tmp_path / "fake").exists()


def test_archive(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    shutil.copytree(
        ROOT, root, ignore=shutil.ignore_patterns(".*", "__pycache__", "heldout_*")
    )
    assert not (root / ".git").exists()
    data = read(RESULT / "validation_paired_vectors.json")
    for name, payload in artifacts(
        data, OPEN, {"binding": sha(BINDING), "synthetic": True}
    ).items():
        (root / "results" / name).write_bytes(payload)
    msg = subprocess.check_output(
        [sys.executable, "-S", "score_frozen.py", "replay", "--verify"],
        cwd=root,
        text=True,
    )
    print(msg.strip())
    assert msg.strip() == "Held-out replay verified."
    receipt = root / "results" / "heldout_receipt.json"
    receipt.write_text(json.dumps({"record": {"binding": "invalid"}}))
    with pytest.raises(ValueError):
        replay(root / "results")
