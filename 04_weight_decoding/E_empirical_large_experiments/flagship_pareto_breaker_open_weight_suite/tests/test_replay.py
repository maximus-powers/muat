from __future__ import annotations

import copy
import gzip
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import development
import score_frozen as score
from metrics import (
    PRIMARY,
    ROSTER,
    Row,
    canonical,
    floor,
    holm,
    judge,
    load,
    paired,
    parse,
    retention,
    sha,
    validate_panel,
    veto,
)
from synthetic import fixture


@pytest.fixture(scope="module")
def evidence() -> tuple[Row, Row]:
    return score.inspect(score.ROOT)


def test_current_state(evidence: tuple[Row, Row]) -> None:
    dev, pin = evidence
    result = score.verify()
    assert result["binding"] == pin and dev["max_error"] <= 5.56e-17
    assert result["kind"] in {"sealed", "synthetic", "production"}
    assert len(ROSTER) == 17 and len(PRIMARY) == 8
    assert set(PRIMARY).issubset(ROSTER)
    assert set(ROSTER).isdisjoint({"32B-ties", "32B-moe"})


def test_export_copy(tmp_path: Path, evidence: tuple[Row, Row]) -> None:
    dev, pin = evidence
    folder = tmp_path / "study"
    shutil.copytree(
        score.ROOT, folder, ignore=shutil.ignore_patterns(*score.CACHES, *score.EXTRA)
    )
    assert score.verify(folder)["kind"] == "sealed"
    sim = fixture(folder, dev, pin)
    blob = gzip.compress(canonical(sim), mtime=0)
    path = folder / score.EXPORT
    path.write_bytes(blob)
    with pytest.raises(ValueError, match="incomplete"):
        score.verify(folder)
    (folder / score.SUM).write_bytes(score.lines({score.EXPORT: sha(blob)}))
    report = score.verify(folder)
    assert report["kind"] == "synthetic" and not report["stock_failures"]
    for arm in PRIMARY:
        r = report["arms"][arm]
        assert [
            r[s][t]["n"] for s in ("full", "fresh") for t in ("including_mbpp", "clean")
        ] == [575, 511, 439, 375]
        assert r["holm_p"] == 1 and not r["confirmed"]
        assert r["retention"]["pooled"]["n"] == 128
    path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        score.verify(folder)
    path.write_bytes(blob)
    (folder / "PROTOCOL.md").open("ab").write(b"x")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        score.verify(folder)


def test_disconnected_cli() -> None:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.check_output(
        [sys.executable, "-S", "score_frozen.py", "--verify"], cwd=score.ROOT, env=env
    )
    assert b"Study 47 sealed." in out or parse(out)["kind"] in (
        "synthetic",
        "production",
    )


def test_real_claim_cannot_accept_fixture(evidence: tuple[Row, Row]) -> None:
    dev, pin = evidence
    obj = fixture(score.ROOT, dev, pin)
    obj["kind"] = "production"
    with pytest.raises(ValueError, match="sealed question"):
        score.partition(score.ROOT, dev, obj["index"], False)
    obj["index"]["humaneval"].pop()
    with pytest.raises(ValueError):
        score.partition(score.ROOT, dev, obj["index"], True)


@pytest.mark.parametrize(
    "invalid",
    [
        ["pass", "invalid"],
        ["x", "pass"],
        ["error", "pass"],
        ["pass"],
        ["pass", "pass", "fail"],
        ["pass", False],
    ],
)
def test_bad_status(invalid: list[object]) -> None:
    with pytest.raises(ValueError):
        judge(invalid, False)


def test_judges_and_pairing() -> None:
    valid = ("pass", "fail", "timeout")
    for base_s in valid:
        for plus_s in valid:
            assert judge([base_s, plus_s], False) == int(
                base_s == "pass" and plus_s == "pass"
            )
    assert judge(["pass"], True) == 1
    assert judge(["fail"], True) == judge(["timeout"], True) == 0
    with pytest.raises(ValueError):
        judge(["error"], True)
    r = {"scores": {"mbpp": {"7": 1}}, "statuses": {"Mbpp/42": ["pass", "pass"]}}
    ids = {"mbpp": [7]}
    code = {"mbpp": {"ids": ["Mbpp/42"]}}
    assert validate_panel("mbpp", r, ids, code)
    with pytest.raises(ValueError):
        validate_panel("mbpp", r, {"mbpp": [8]}, code)
    with pytest.raises(ValueError):
        validate_panel("mbpp", r, ids, {"mbpp": {"ids": ["Mbpp/99"]}})
    with pytest.raises(ValueError):
        parse('{"x":0,"x":1}')


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("token_ids", [151645, 2]),
        ("total_4grams", 999),
        ("unique_4grams", -1),
        ("finish_reason", "error"),
        ("stopped_on_eos", False),
        ("prose_logprobs", [float("nan")]),
        ("prose_logprobs", [math.inf]),
        ("prose_token_count", 0),
    ],
)
def test_witness_failure(field: str, value: object) -> None:
    row = load(score.ROOT / "selection_smoke.json")["retention"]["retention"][
        "witnesses"
    ][0]
    ids = [row["id"]]
    assert retention([row], ids)["eos"] == 1
    with pytest.raises(ValueError):
        retention([], ids)
    with pytest.raises(ValueError):
        retention([row, row], ids * 2)
    row[field] = value
    if field == "prose_logprobs":
        row["prose_token_count"] = 1
    with pytest.raises(ValueError):
        retention([row], ids)


def test_direction_family_and_veto() -> None:
    a = {"t": {str(i): 1 for i in range(6)}}
    b = {"t": dict.fromkeys(a["t"], 0)}
    result = paired(a, b)
    assert result["p_greater"] == 1 / 64 and result["p_two_sided"] == 1 / 32
    assert paired(b, a)["p_greater"] == paired(a, a)["p_greater"] == 1
    assert holm({"a": 0.01, "b": 0.015, "c": 0.2}) == {"a": 0.03, "b": 0.03, "c": 0.2}
    base = dict(eos=1.0, repetition=0.01, perplexity=10.0)
    assert not veto(base, base)
    assert veto(dict(base, eos=0.98), base) == ["relative EOS"]
    assert "absolute EOS" in veto(dict(base, eos=0.4), base)
    assert veto(dict(base, perplexity=10.06, repetition=0.012), base) == [
        "repetition",
        "perplexity",
    ]
    assert floor(4, 4, 5) == 0 and floor(5, 6, 5) < 0.5
    assert floor(10, 10, 64) == 0.65
    assert floor(12, 20, 49) == pytest.approx(0.3550510257216822)


def test_panel_coverage(evidence: tuple[Row, Row]) -> None:
    dev, pin = evidence
    sim = fixture(score.ROOT, dev, pin)
    broken = copy.deepcopy(sim)
    del broken["arms"]["3B-A"]["live"]
    with pytest.raises(ValueError):
        score.heldout(score.ROOT, broken, dev, pin)
    assert development.ids_for(sim["index"])["retention"]


def test_conjunctive_decision(evidence: tuple[Row, Row]) -> None:
    from metrics import compare, SIZES, Scores
    from panels import PANELS

    dev, pin = evidence
    sim = fixture(score.ROOT, dev, pin)
    _, fresh = score.partition(score.ROOT, dev, sim["index"], True)
    scores: dict[str, Scores] = {
        arm: {t: v for g in PANELS for t, v in rows[g]["scores"].items()}
        for arm, rows in sim["arms"].items()
    }
    guards = {
        arm: dict(pooled=dict(eos=1.0, repetition=0.003, perplexity=18.0))
        for arm in scores
    }
    for name in PRIMARY[:3]:
        for t, v in scores[name].items():
            if name == PRIMARY[2] and fresh[t]:
                continue
            scores[name][t] = dict.fromkeys(v, 1)
    guards[PRIMARY[1]]["pooled"]["eos"] = 0.25
    report = compare(scores, guards, dev["floors"], fresh)
    assert [name for name in PRIMARY if report["arms"][name]["confirmed"]] == [
        PRIMARY[0]
    ]
    assert report["arms"][PRIMARY[1]]["holm_p"] < 0.05
    assert report["arms"][PRIMARY[2]]["fresh"]["clean"]["p_greater"] == 1
    base = scores[SIZES[0]]["math_500"]
    scores[SIZES[0]]["math_500"] = dict.fromkeys(base, 0)
    invalid = compare(scores, guards, dev["floors"], fresh)
    assert invalid["stock_failures"] == [("3B", "math_500")]
    assert not any(invalid["arms"][name]["confirmed"] for name in PRIMARY)


def test_two_review_scopes(evidence: tuple[Row, Row], tmp_path: Path) -> None:
    from stage2_recovery import records

    _, pin = evidence
    source = pin["production"]
    assert source["binding"]["scope"] == score.SCOPE
    assert pin["scope"] == score.SCOPE + "_recovery"
    assert len(source["records"]) == 119
    assert records.BINDING not in pin["files"]
    assert pin["recovery_binding_sha256"] == sha(
        (score.ROOT / records.BINDING).read_bytes()
    )
    assert pin["checksums"] == sha((score.ROOT / "SHA256SUMS").read_bytes())
    assert (
        pin["workspace_files"] == 111 and pin["workspace_sha256"] == development.LOCKED
    )
    assert (
        sha(
            canonical(
                dict(
                    binding=source["binding"],
                    scope=score.SCOPE,
                    status="independent-pass",
                )
            )
        )
        == records.OLD_REFEREE
    )
    folder = tmp_path / "plain"
    shutil.copytree(
        score.ROOT, folder, ignore=shutil.ignore_patterns(*score.CACHES, *score.EXTRA)
    )
    # Regenerating a local checksum list cannot change the reviewed protocol.
    (folder / "PROTOCOL.md").open("ab").write(b"changed")
    (folder / "SHA256SUMS").write_bytes(score.lines(score.hashes(folder)))
    with pytest.raises(ValueError, match="recovery binding"):
        score.inspect(folder)
