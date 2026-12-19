"""Synthetic checks use no numeric observations from the reserved repositories."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

import confirmation as coordinator
from cohort import DEV, N, WIDTHS, WORKERS, coverage, panel_ids, positions
from metrics import ARMS, SUITES, Row, decision, fidelity, holm, pack, paired, sha
from outcomes import check_panel
import reserved
from score_frozen import ROOT, EXPORT, SUM, read, referee, verify


@pytest.mark.parametrize("args", [[], ["--authorization", "wrong"]])
def test_required_authorization(args: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-S", "confirmation.py", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert ("human authorization" if args else "--authorization") in result.stderr


@pytest.fixture(scope="module")
def binding() -> Row:
    return verify(sealed=True)


def test_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binding: Row) -> None:
    token = "example"
    monkeypatch.setattr(coordinator, "EXPECTED_AUTH_SHA256", sha(token.encode()))
    path = tmp_path / "referee.json"
    rec = referee(binding)
    with pytest.raises(ValueError):
        coordinator.review(token, binding, tmp_path)
    path.write_bytes(pack(rec) + b"\n")
    assert coordinator.review(token, binding, tmp_path) == rec
    with pytest.raises(ValueError):
        coordinator.review("wrong", binding, tmp_path)
    for field in binding:
        path.write_bytes(pack(dict(rec, binding={**binding, field: "0" * 64})) + b"\n")
        with pytest.raises(ValueError):
            coordinator.review(token, binding, tmp_path)
    for change in (dict(status="pending"), dict(scope="different"), dict(extra=True)):
        path.write_bytes(pack(dict(rec, **change)) + b"\n")
        with pytest.raises(ValueError):
            coordinator.review(token, binding, tmp_path)


def test_preclaim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binding: Row
) -> None:
    audit = tmp_path / "audit"
    base = tmp_path / "output"
    audit.mkdir()
    base.mkdir()
    registry = Mock()
    output = Mock()
    monkeypatch.setattr(coordinator, "EXPECTED_AUTH_SHA256", sha(b"example"))
    monkeypatch.setattr(coordinator, "verify", lambda *a, **kw: binding)
    (audit / "referee.json").write_bytes(pack(referee(binding)) + b"\n")
    monkeypatch.setattr(
        reserved, "prepare", Mock(side_effect=ValueError("invalid panel"))
    )
    with pytest.raises(ValueError, match="invalid panel"):
        coordinator.coordinate(
            "example", binding, ROOT, audit, base, output, registry, None, "in-fixture"
        )
    registry.put.assert_not_called()
    output.commit.assert_not_called()
    assert coordinator.state(base) == "0/0/0/0/0"


@pytest.mark.parametrize("n", [1, 5, 10, 12, 13, N])
def test_partitions(n: int) -> None:
    shards = [positions(i, n) for i in range(WORKERS)]
    assert sorted(j for group in shards for j in group) == list(range(n))
    assert sum(not group for group in shards) == max(0, WORKERS - n)


@pytest.mark.parametrize("n", [1, 5, 10])
def test_tensor_panels(n: int) -> None:
    torch = pytest.importorskip("torch")
    pin = dict(
        response=[[i, "c", 0] for i in range(n)], bridge=[[i, 0, 1] for i in range(n)]
    )
    panels = []
    for ids, width in zip(panel_ids(pin), WIDTHS, strict=True):
        rows = len(ids)
        charts = torch.zeros(rows, dtype=torch.long)
        panels.append(
            dict(
                x=torch.zeros(rows, 128),
                src=charts,
                dst=charts,
                y=torch.arange(rows * width, dtype=torch.float32).view(rows, width),
            )
        )
    shards = reserved.partition(panels, pin)
    assert sum(len(s["0"]["ids"]) for s in shards) == N
    assert sum(len(s["2"]["ids"]) for s in shards if "2" in s) == n
    panels[1]["src"][0] = 6
    with pytest.raises(ValueError):
        reserved.partition(panels, pin)


def fake_panel(ids: list[int], width: int) -> Row:
    truth = [[float(i % 7), 1.0] + [0.0] * (width - 2) for i in ids]
    stats = fidelity(truth, truth, width)
    return dict(
        n=len(ids),
        ids=ids,
        target=truth,
        arms={name: dict(prediction=truth, metrics=stats.copy()) for name in ARMS},
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cosine", 3.0),
        ("mse", -0.015625),
        ("sse", -4),
        ("mse", 0.1),
        ("r2", 2),
        ("tss", 0),
        ("sse", float("nan")),
        ("dot", 1e6),
        ("cosine", float("inf")),
    ],
)
def test_worker_statistics(field: str, value: float) -> None:
    panel = fake_panel([0, 1], 128)
    check_panel(panel, [0, 1], 128)
    panel["arms"][ARMS[2]]["metrics"][field] = value
    with pytest.raises(ValueError):
        check_panel(panel, [0, 1], 128)


@pytest.mark.parametrize("count", [0, 2.0, True, -2, 3])
def test_counts(count: object) -> None:
    panel = fake_panel([1, 2], 2)
    with pytest.raises(ValueError):
        check_panel(dict(panel, n=count), [1, 2], 2)
    with pytest.raises(ValueError):
        check_panel(panel, [1, 1], 2)
    with pytest.raises(ValueError):
        check_panel(panel, [1, 2], 128)


def test_fidelity() -> None:
    r = fidelity([[1.0, 0.0], [-1.0, 0.0]], [[-1.0, 0.0], [1.0, 0.0]], 2)
    assert r == dict(mse=2.0, sse=8.0, tss=2.0, r2=-3.0, cosine=-1.0)
    assert fidelity([[0.0]], [[1.0]], 1)["r2"] is None
    with pytest.raises(ValueError):
        fidelity([[0.0]], [[float("inf")]], 1)


def test_inference() -> None:
    assert paired([1, 0, 1, -1, 1])["p_greater"] == 5 / 16
    assert paired([0, 0])["p_greater"] == 1
    assert paired([1] * 12)["paired_ci95"] == [1, 1]
    assert holm(dict(a=0.01, b=0.011, c=0.02, d=0.8)) == dict(
        a=0.04, b=0.04, c=0.04, d=0.8
    )
    tests = {k: paired([1.0] * 10) for k in (*ARMS[4:], *SUITES)}
    retention = {k: paired([0.0] * 12) for k in SUITES}
    assert decision(tests, retention, independent=True)[
        "confirmed_joint_behavioral_gain"
    ]
    assert not decision(tests, retention, independent=False)[
        "confirmed_joint_behavioral_gain"
    ]
    retention[SUITES[0]]["delta"] = -1e-12
    assert not decision(tests, retention, independent=True)[
        "confirmed_joint_behavioral_gain"
    ]
    retention[SUITES[0]]["delta"] = 0
    for item in tests.values():
        item["p_greater"] = 0.01
    assert not decision(tests, retention, independent=True)[
        "confirmed_joint_behavioral_gain"
    ]


@pytest.fixture(scope="module")
def cohort() -> tuple[Row, Row]:
    roster = dict(
        development=[f"d{i:06d}" for i in range(DEV)],
        reserved=[f"r{i:06d}" for i in range(N)],
    )
    pin = read(ROOT / "splits_manifest.json")["confirmation"]
    pin.update(
        repository_sha256=sha(pack(roster["reserved"])),
        development_sha256=sha(pack(roster["development"])),
    )
    return roster, pin


def test_membership(cohort: tuple[Row, Row]) -> None:
    roster, pin = cohort
    coverage(roster, pin)
    names = roster["reserved"]
    for bad in (
        names[:-1],
        names[:10],
        names + [names[0]],
        names[:-1] + [names[-2]],
        names[:-1] + ["z"],
    ):
        with pytest.raises(ValueError):
            coverage(dict(roster, reserved=bad), pin)
    overlap = roster["development"][:-1] + [names[-1]]
    with pytest.raises(ValueError, match="crossing"):
        coverage(
            dict(roster, development=overlap),
            dict(pin, development_sha256=sha(pack(overlap))),
        )


def offline(root: Path) -> Row:
    run = subprocess.run(
        [sys.executable, "-S", "score_frozen.py", "--verify"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    obj: Row = json.loads(run.stdout)
    return obj


def test_portable_confirmation(
    tmp_path: Path,
    cohort: tuple[Row, Row],
    binding: Row,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roster, pin = cohort
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        name = line.split("  ")[1]
        dest = tmp_path / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    sums = tmp_path / "SHA256SUMS"
    shutil.copyfile(ROOT / "SHA256SUMS", sums)
    assert not (tmp_path / ".git").exists() and offline(tmp_path) == binding
    # Independently freeze the synthetic names before generating numeric rows.
    split = tmp_path / "splits_manifest.json"
    split.write_bytes(pack(dict(read(split), confirmation=pin)) + b"\n")
    sums.write_text(sums.read_text().replace(binding["split"], sha(split.read_bytes())))
    mock = verify(tmp_path, sealed=True)
    rows = []
    for j in range(WORKERS):
        panels = {
            str(k): fake_panel(ids[j::WORKERS], WIDTHS[k])
            for k, ids in enumerate(panel_ids(pin))
        }
        rows.append(dict(partition=j, count=panels["0"]["n"], panels=panels))
    import numpy as np

    shards = [
        {key: dict(y=np.asarray(p["target"])) for key, p in row["panels"].items()}
        for row in rows
    ]
    monkeypatch.setattr(reserved, "prepare", lambda study: (roster, shards))
    monkeypatch.setattr(coordinator, "EXPECTED_AUTH_SHA256", sha(b"example"))
    audit = tmp_path / "audit"
    base = tmp_path / "output"
    audit.mkdir()
    base.mkdir()
    (audit / "referee.json").write_bytes(pack(referee(mock)) + b"\n")
    registry = Mock()
    registry.put.return_value = True
    worker = Mock()
    worker.starmap.return_value = rows
    commitment = coordinator.coordinate(
        "example", mock, tmp_path, audit, base, Mock(), registry, worker, "in-synthetic"
    )
    assert coordinator.state(base) == "1/1/1/1/1"
    registry.put.assert_called_once()
    for name in (EXPORT, SUM):
        shutil.copyfile(base / name, tmp_path / name)
    blob = (tmp_path / EXPORT).read_bytes()
    assert sha(blob) == commitment["results"]
    report = json.loads(gzip.decompress(blob))["report"]
    assert report["scores"]["0"][ARMS[0]]["n"] == N
    assert not report["inference"]["confirmed_joint_behavioral_gain"]
    checksum = tmp_path / SUM
    assert offline(tmp_path)["heldout"] == report
    checksum.write_text("incomplete")
    with pytest.raises(ValueError, match="checksum"):
        verify(tmp_path)


def test_measured_inputs(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    import numpy as np
    from metrics import CHARTS
    from prepare import digest

    base = tmp_path / "bundle"
    base.mkdir()
    name = "live/a.npz"
    (tmp_path / "live").mkdir()
    values = np.random.default_rng(49).normal(size=(578, 4))
    np.savez(
        tmp_path / name,
        meta=json.dumps(dict(repo="a", revision="1")),
        causal_text_llm=values,
    )
    pq.write_table(
        pa.table(
            dict(
                repo=["a"],
                family=[CHARTS[0]],
                revision=["1"],
                split=["heldout"],
                parameters=[10],
                z_omni=[[0.0, 1.0]],
            )
        ),
        base / "atlas.parquet",
    )
    (base / "panels.json").write_bytes(pack(dict(indices=list(range(256)))))
    cases = {"a": {CHARTS[0]: dict(pc=[1.0, 2.0]), CHARTS[1]: dict(pc=[3.0, 4.0])}}
    (base / "heldout_input.json.gz").write_bytes(gzip.compress(pack(cases)))
    manifest = dict(
        artifacts={p.name: digest(p) for p in base.iterdir()},
        live_responses={name: digest(tmp_path / name)},
    )
    (base / "manifest.json").write_bytes(pack(manifest))
    pin = dict(response=[[0, "component", 0]], bridge=[[0, 1, 0], [0, 0, 1]])
    pop, response, bridge = reserved.targets(base, dict(reserved=["a"]), pin)
    assert pop["x"].shape == response["x"].shape == response["y"].shape == (1, 128)
    assert bridge["y"].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    (tmp_path / name).write_bytes(b"")
    with pytest.raises(ValueError, match="functional response"):
        reserved.targets(base, dict(reserved=["a"]), pin)
