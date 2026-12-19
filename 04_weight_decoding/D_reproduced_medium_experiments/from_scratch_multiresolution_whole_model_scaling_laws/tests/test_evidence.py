"""Evidence checks that run without access to model weights or sealed panels."""

from __future__ import annotations

import gzip
import json
import math
import socket
import subprocess
import sys
from copy import deepcopy
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from confirmation import verify as verify_custody
from metrics import benchmark, grams, replay, retention, routes, validate_print
from score_frozen import ROOT, packages, verify


@cache
def frozen_data() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        gzip.decompress((ROOT / "development.json.gz").read_bytes())
    )
    return data


def development() -> dict[str, Any]:
    # Mutation tests edit only the small control records. Share read-only witnesses.
    data = frozen_data()
    return dict(
        data,
        atlas=deepcopy(data["atlas"]),
        prints=deepcopy(data["prints"]),
        installations=deepcopy(data["installations"]),
        measurements={k: dict(v) for k, v in data["measurements"].items()},
    )


def split() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((ROOT / "splits_manifest.json").read_bytes())
    return data


def test_closed_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Network use")

    monkeypatch.setattr(socket, "socket", deny)
    board = verify()
    assert len(board["models"]) == 44
    assert board["status"] == "frozen" and board["eligible"] is False


def test_plain_archive(tmp_path: Path) -> None:
    for line in (ROOT / "SHA256SUMS").read_text().splitlines() + ["  SHA256SUMS"]:
        name = line.split("  ", 1)[1]
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    assert not (tmp_path / ".git").exists()
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            "-c",
            "import socket,runpy; socket.socket=None; runpy.run_path('score_frozen.py',run_name='__main__')",
            "--verify",
        ],
        cwd=tmp_path,
        check=True,
        timeout=20,
    )
    (tmp_path / "extra").write_text("unknown")
    with pytest.raises(ValueError, match="Archive drift"):
        verify(tmp_path)


def test_source_tree() -> None:
    packages(ROOT)
    if (ROOT.parents[1] / "weight-decoding" / "src").exists():
        packages(ROOT, ROOT.parents[2])


def witness(ids: list[int], stop: bool, total: int, unique: int) -> dict[str, Any]:
    return dict(
        token_ids=ids,
        stopped_on_eos=stop,
        finish_reason="stop" if stop else "length",
        total_4grams=total,
        unique_4grams=unique,
    )


def test_cap_eos() -> None:
    assert grams(witness([3] * 511 + [151645], False, 508, 1)) == (508, 1)
    assert grams(witness([3] * 512, False, 509, 1)) == (509, 1)
    assert grams(witness([1, 2, 3, 4, 151643], True, 1, 1)) == (1, 1)
    assert grams(witness([3] * 511 + [151645], True, 508, 1)) == (508, 1)
    with pytest.raises(ValueError):
        grams(witness([5] * 512, False, 509, True))


@pytest.mark.parametrize(
    "ids,stop",
    [
        ([], False),
        ([3] * 511, False),
        ([1, 2, 3], True),
        ([151643, 1, 151645], True),
        ([152064, 151643], True),
        ([4] * 513, False),
    ],
)
def test_invalid_boundary(ids: list[int], stop: bool) -> None:
    with pytest.raises(ValueError):
        grams(witness(ids, stop, 0, 0))


def test_weighted_ppl() -> None:
    rows = [
        dict(
            witness([1, 151643], True, 0, 0),
            id=i,
            prose_logprobs=[-1.0] if i < 64 else [-2.0, -3.0],
        )
        for i in range(128)
    ]
    assert retention(rows, list(range(128)))["ppl"] == pytest.approx(math.exp(2))
    rows[0]["prose_logprobs"] = [math.nan]
    with pytest.raises(ValueError):
        retention(rows, list(range(128)))


def test_routes() -> None:
    atlas = development()["atlas"]
    counts = routes(atlas)
    assert (
        counts["gsm8k"],
        counts["mbpp"],
        counts["leaderboard_bbh"],
        counts["math_500"],
    ) == (0, 1, 4, 8)
    atlas["routes"]["gsm8k"].append("absent")
    with pytest.raises(ValueError):
        routes(atlas)


def test_no_claims() -> None:
    m = split()
    verify_custody(m)
    m["stage2"]["counts"]["claims"] = 1
    with pytest.raises(ValueError):
        verify_custody(m)
    dev = development()
    dev["status"] = "complete"
    with pytest.raises(ValueError):
        replay(dev, split())


def test_no_target_substitution() -> None:
    dev = development()
    p = dev["prints"]["mamba-1.4b"]
    p["target"]["revision"] = "0" * 40
    with pytest.raises(ValueError):
        validate_print("mamba-1.4b", p, dev["atlas"])


def test_checkpoint_reuse() -> None:
    dev = development()
    p = dev["prints"]
    p["circuit-16"]["sha256"] = p["dense-16"]["sha256"]
    with pytest.raises(ValueError):
        replay(dev, split())


def test_wrong_version() -> None:
    with pytest.raises(ValueError):
        benchmark("gsm8k", dict(package="lm_eval", version="other"), split())


def test_evaluator_record() -> None:
    data = development()
    data["installations"]["lm_eval"]["verified_files"] -= 1
    with pytest.raises(ValueError, match="Installation drift"):
        replay(data, split())


def test_lexical_budgets() -> None:
    data = development()
    rows = data["lexical"]["rows"]
    assert [row["tokens"] for row in rows] == [256, 4096, 65536, 262144, 1048576]
    assert rows[-1]["distinct"] == 151935
    assert len({row["sketch_bytes"] for row in rows}) == 1


def test_induction_schedule() -> None:
    from metrics import canonical, induction, induction_inputs, sha

    trials = induction_inputs()
    assert len(trials) == 32
    assert all(
        ids[offset:] == ids[:2] and ids[2] == target and len(set(ids)) == offset
        for offset, ids, target in trials
    )
    witnesses = [
        dict(offset=o, prompt=sha(canonical(ids)), target=t, prediction=t)
        for o, ids, t in trials
    ]
    assert set(induction(witnesses).values()) == {4}
    witnesses[-1]["prediction"] = 152064
    with pytest.raises(ValueError, match="prediction"):
        induction(witnesses)


def test_mixed_upstream_items() -> None:
    rec = deepcopy(development()["measurements"]["dense-16"]["leaderboard_bbh"])
    assert benchmark("leaderboard_bbh", rec, split()) == {"correct": 4, "n": 12}
    rec["scores"].pop(next(iter(rec["scores"])))
    with pytest.raises(ValueError, match="Item coverage"):
        benchmark("leaderboard_bbh", rec, split())


def test_no_unwitnessed_print() -> None:
    dev = development()
    del dev["prints"]["condition-code"]
    with pytest.raises(ValueError, match="Print roster"):
        replay(dev, split())


def test_missing_tensor() -> None:
    dev = development()
    p = dev["prints"]["circuit-96"]
    del p["stored"]["shapes"]["95.atoms.gate"]
    with pytest.raises(ValueError, match="Tensor layout"):
        validate_print("circuit-96", p, dev["atlas"])


def test_missing_task() -> None:
    dev = development()
    del dev["measurements"]["dense-16"]["humaneval"]
    with pytest.raises(ValueError, match="Missing diagnostics"):
        replay(dev, split())
