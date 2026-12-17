"""Offline controls never import weights or issue a reserved query."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import requests
from analyze import analyze, cohort_counts
from panel import panel, vault
from score_frozen import ROOT, authorize, replay, verify
from stage2_scorer.evaluate_heldout import input_id, reserve
from statistics_panel import paired


def test_panel() -> None:
    prompts, answers = panel(43491)
    original, twin = vault(43491)
    assert len(set(prompts)) == len(answers) == 576
    assert set(prompts).isdisjoint(original + twin)
    assert set(original).isdisjoint(twin)
    assert all(a.split("=")[1] == b.split("=")[1] for a, b in zip(original, twin))


def test_input_ids() -> None:
    for valid in ("in-ABC132", "in-abc:2728-0"):
        assert input_id(valid) == valid
    for bad in ("in-", "in-x:1", "in-x:-1", "in-x:1-2\n", "abc", None):
        with pytest.raises(ValueError):
            input_id(bad)
    for value in (
        "",
        "yes",
        "human:test",
        "human:00000000-0000-0000-0000-000000000000",
    ):
        with pytest.raises(ValueError):
            authorize(value)


class Claims(dict[str, Any]):
    def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self:
            return False
        self[key] = value
        return True


class Volume:
    committed = False

    def reload(self) -> None:
        pass

    def commit(self) -> None:
        self.committed = True


def test_barriers(tmp_path: Path) -> None:
    claims = Claims()
    volume = Volume()
    args = (
        tmp_path,
        claims,
        volume,
        "test",
        "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "in-ABC123:1-2",
        "f" * 64,
    )
    record = reserve(*args)
    assert (
        volume.committed
        and json.loads((tmp_path / "lock.json").read_text()) == record == claims["test"]
    )
    with pytest.raises(RuntimeError):
        reserve(*args)
    claims.clear()
    with pytest.raises(RuntimeError):
        reserve(*args)
    assert not claims


def test_order_statistics() -> None:
    assert paired([1] * 128, [0] * 128)["paired_95_counts"] == [128, 128]
    with pytest.raises(ValueError):
        paired([True] * 128, [0] * 128)


def measurements(reserved: int, failures: int) -> dict[str, Any]:
    headers = json.loads((ROOT / "results/headers.json").read_text())["rows"]
    rows: list[dict[str, Any]] = []
    remaining = {1: 5, 2: reserved}
    for header in headers:
        if header["status"] != "eligible":
            continue
        stage = header["stage"]
        row: dict[str, Any] = {"repo": header["repo"]}
        if remaining[stage]:
            remaining[stage] -= 1
            row.update(
                gate="pass",
                fingerprint=[[1.0, -1.0, 0.0, 0.0]] * 256,
                correct=[1, 0, 0, 0] * 80,
                evidence={"p_value": 1.0, "min_k_score": -5.0, "gap": 0.0},
                decoy={"p_value": 0.001, "min_k_score": -1.0, "gap": 3.0},
            )
        elif stage == 2 and failures:
            failures -= 1
            row.update(error="infrastructure", reason="Timeout")
        else:
            row["gate"] = "collapsed" if len(rows) % 2 else "nonfinite"
        rows.append(row)
    return {"rows": rows}


def synthetic() -> dict[str, Any]:
    headers = json.loads((ROOT / "results/headers.json").read_text())["rows"]
    data = measurements(50, 12)
    results = analyze(headers, data, sealed=True)
    return {"measurements": data, "binding": verify(), **results}


def test_synthetic_replay() -> None:
    data = synthetic()
    assert data["n_open_measured"] == 5
    assert data["n_reserved_measured"] == 50
    assert data["n_infra_failures"] == 12
    replay(data, verify())
    for key in ("n_open_measured", "n_reserved_measured", "n_infra_failures"):
        with pytest.raises(ValueError, match="donor admission"):
            replay(data | {key: data[key] + 1}, verify())
    for prefix in ("500", "1000"):
        pool = data["selection"][prefix]["unquarantined"]
        pool["admitted"] -= 1
        with pytest.raises(ValueError, match="donor admission"):
            replay(data, verify())
        pool["admitted"] += 1
    data["report"]["1000"]["correct"]["oren"] += 1
    with pytest.raises(ValueError, match="replay mismatch"):
        replay(data, verify())


def test_all_reserved_downloads_failed(tmp_path: Path) -> None:
    headers = json.loads((ROOT / "results/headers.json").read_text())["rows"]
    failed = measurements(0, 120)
    assert sum(r.get("gate") == "pass" for r in failed["rows"]) == 5
    assert sum(r.get("error") == "infrastructure" for r in failed["rows"]) == 120
    reason = "insufficient reserved cohort: 0 measured"
    with pytest.raises(ValueError, match=reason):
        analyze(headers, failed, sealed=True)
    # Preserve a coherent zero-delta report and forged positive admission counts.
    forged = synthetic() | {"measurements": failed}
    assert forged["monotone"] and forged["report"]["1000"]["increment"]["delta"] == 0
    artifact = tmp_path / "synthetic.json"
    artifact.write_text(json.dumps(forged))
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(ROOT / "score_frozen.py"),
            "--replay",
            str(artifact),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and reason in result.stderr


@pytest.mark.parametrize(
    ("reserved", "failures", "reason"),
    [(49, 0, "insufficient reserved"), (50, 13, "infrastructure failures")],
)
def test_reserved_thresholds(reserved: int, failures: int, reason: str) -> None:
    headers = json.loads((ROOT / "results/headers.json").read_text())["rows"]
    data = measurements(reserved, failures)
    with pytest.raises(ValueError, match=reason):
        analyze(headers, data, sealed=True)
    with pytest.raises(ValueError, match=reason):
        replay({"measurements": data}, "unused")


def test_pass_requires_a_fingerprint() -> None:
    headers = json.loads((ROOT / "results/headers.json").read_text())["rows"]
    rows = measurements(50, 0)["rows"]
    del next(r for r in rows if r.get("gate") == "pass")["fingerprint"]
    with pytest.raises(ValueError, match="invalid measured donor"):
        cohort_counts(headers, rows, sealed=True)


@pytest.mark.parametrize("status", [401, 404, 429, 500, 503])
def test_http_failures(status: int) -> None:
    from measure import measurement_error

    response = requests.Response()
    response.status_code = status
    result = measurement_error(requests.HTTPError(response=response))
    assert result["error"] == ("excluded" if status in (401, 404) else "infrastructure")
    assert result["reason"] == f"http_{status}"


def test_transport_and_format_failures() -> None:
    from measure import measurement_error

    for exc in (
        requests.Timeout(),
        requests.ConnectionError(),
        OSError(),
        ValueError("bad_digest"),
    ):
        assert measurement_error(exc)["error"] == "infrastructure"
    assert measurement_error(ValueError("rank"))["error"] == "excluded"


def test_open_only() -> None:
    rows = json.loads((ROOT / "results/open.json").read_text())["rows"]
    pins = json.loads((ROOT / "roster.json").read_text())
    open_names = {r["repo"] for r in pins if r["stage"] == 1}
    assert len(open_names) == 500
    for row in rows:
        assert row["repo"] in open_names
        if row.get("gate") == "pass":
            assert len(row["fingerprint"]) == 256
            assert len(row["correct"]) == 320


def test_failed_commit_cannot_be_retried(tmp_path: Path) -> None:
    class FailingVolume(Volume):
        def commit(self) -> None:
            raise OSError("interruption")

    claims = Claims()
    args = (
        tmp_path,
        claims,
        FailingVolume(),
        "test",
        "human:aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "in-ABC123",
        "a" * 64,
    )
    with pytest.raises(OSError):
        reserve(*args)
    assert "test" in claims
    with pytest.raises(RuntimeError):
        reserve(*args)


def test_selection_is_blind_to_validation() -> None:
    from analyze import select

    a = {"repo": "a", "correct": [0] * 64 + [1] * 128 + [0] * 128}
    b = {"repo": "b", "correct": [0] * 192 + [1] * 128}
    assert select([a, b], "pareto_lcb", None) == [a] * 4


def test_clean_selection_does_not_require_a_gain() -> None:
    from analyze import select

    incumbent = {"repo": "a", "correct": [0] * 320}
    challenger = {"repo": "b", "correct": [0] * 64 + [1] + [0] * 255}
    assert (
        select([incumbent, challenger], "pareto_lcb", [incumbent] * 4)
        == [incumbent] * 4
    )
