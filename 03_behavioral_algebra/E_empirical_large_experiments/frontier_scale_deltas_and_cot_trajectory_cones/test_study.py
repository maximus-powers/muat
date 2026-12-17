import hashlib
import json
from importlib import import_module
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from contrasts import METHODS, summarize
from panel import forms
from score_frozen import KEY, encode, human, replay, task

scorer = import_module("stage2_scorer.evaluate_heldout")
AUTH = "human:00000000-0000-4000-8000-000000000001"
BOUND = "a" * 64
OWNER = "in-test:1-0"


def test_open_splits() -> None:
    fit = forms(0, 16)
    validation = forms(16, 8)
    for a, b in zip(validation[2::4], forms(16, 8, clean=True)[2::4], strict=True):
        assert (
            a.prefix == b.prefix
            and a.suffix == b.suffix
            and a.reasoning != b.reasoning
            and a.correct != b.correct
        )
    assert len(fit) == 256
    assert not {p.family for p in fit}.intersection(p.family for p in validation)
    assert not {p.prefix for p in fit}.intersection(p.prefix for p in validation)
    assert all("redo product" in p.suffix for p in fit[2::4])


def test_open_benchmark_signatures() -> None:
    from behavioral_fingerprinting.decontamination import (
        BENCHMARK_FORMATS,
        scan_overlap,
    )

    prefixes = sorted({p.prefix for p in forms(0, 24)})
    assert len(prefixes) == 96
    assert scan_overlap({"open": prefixes}, BENCHMARK_FORMATS).passed


def test_bootstrap() -> None:
    rows = {
        rec: {
            name: {
                "families": [[1, 2, 3, 4, 2] if name == "dynamic" else [0, 0, 0, 0, 0]]
                * 8,
                "ppl_ratio": 1.01,
                "bug_margin": 0.0,
            }
            for name in METHODS
        }
        for rec in ("2", "4")
    }
    assert summarize(rows, 8)["2/A/native/reversal"]["lower"] == 24
    rows["2"]["native"]["ppl_ratio"] = 1.011
    assert not summarize(rows, 8)["2/A/native/reversal"]["pass"]
    rows["2"]["dynamic"]["families"] = [[0, 0, 0, 5]] * 8
    with pytest.raises(ValueError):
        summarize(rows, 8)


def test_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for valid in ("in-x", "in-abc123:100-0"):
        task(valid)
    for invalid in ("in-x:1", "in-", "in-x:1-2x", "foo"):
        with pytest.raises(ValueError):
            task(invalid)
    with pytest.raises(ValueError):
        human("human:someone")
    monkeypatch.setattr(scorer.modal, "current_input_id", lambda: OWNER)
    monkeypatch.setattr(scorer.modal, "current_function_call_id", lambda: "fc-test")
    claim = MagicMock()
    vol = Mock()
    lock = tmp_path / "mock"
    claim.put.return_value = False
    with pytest.raises(FileExistsError):
        scorer.reserve(claim, lock, BOUND, AUTH, vol)
    assert not lock.exists()
    claim.put.return_value = True
    claim.__getitem__.return_value = scorer.current_claim(BOUND, AUTH)
    scorer.reserve(claim, lock, BOUND, AUTH, vol)
    vol.commit.assert_called_once()
    vol.reload.assert_called_once()
    with pytest.raises(FileExistsError):
        scorer.reserve(claim, lock, BOUND, AUTH, vol)
    assert claim.put.call_args.kwargs == {"skip_if_exists": True}


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing lock",
        "corrupt lock",
        "wrong lock",
        "missing claim",
        "corrupt claim",
        "wrong claim",
        "binding",
        "authorization_sha256",
        "input",
        "call",
        "key",
        "changed input",
        "changed call",
    ],
)
def test_persisted_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    import capture
    import panel

    events: list[str] = []
    lock = tmp_path / "stage2.lock"
    claims = MagicMock()
    stored: dict[str, dict[str, str]] = {}
    vol = Mock()
    monkeypatch.setattr(scorer, "VOL", vol)
    monkeypatch.setattr(scorer, "LOCK", lock)
    monkeypatch.setattr(scorer, "OUTPUT", tmp_path / "heldout")
    monkeypatch.setattr(scorer, "ROOT", tmp_path)
    monkeypatch.setattr(scorer, "HERE", tmp_path)
    monkeypatch.setattr(scorer, "registry", lambda: claims)
    monkeypatch.setattr(scorer, "verify", lambda: BOUND)
    monkeypatch.setattr(capture, "metadata", Mock())
    monkeypatch.setattr(scorer.modal, "current_input_id", lambda: OWNER)
    monkeypatch.setattr(scorer.modal, "current_function_call_id", lambda: "fc-test")
    (tmp_path / "open").mkdir()
    (tmp_path / "results").mkdir()
    receivers = {}
    for rec in ("2", "4"):
        (tmp_path / f"open/edits_{rec}.pt").write_bytes(b"mock")
        receivers[rec] = {"edit_sha256": hashlib.sha256(b"mock").hexdigest()}
    (tmp_path / "results/development.json").write_bytes(
        encode({"receivers": receivers})
    )

    def put(key: str, value: dict[str, str], *, skip_if_exists: bool) -> bool:
        assert key == KEY and skip_if_exists and not stored
        events.append("claim")
        stored[key] = value.copy()
        return True

    def commit(*, skip_reload: bool = True) -> None:
        assert skip_reload and lock.read_bytes() == encode(stored[KEY])
        events.append("commit-lock")

    def reload() -> None:
        events.append("reload")
        if not stored:
            return
        if fault == "missing lock":
            lock.unlink()
        elif fault == "corrupt lock":
            lock.write_bytes(b"{")
        elif fault == "wrong lock":
            lock.write_bytes(encode(stored[KEY] | {"call": "fc-other"}))
        elif fault == "missing claim":
            stored.clear()
        elif fault == "corrupt claim":
            stored[KEY] = {}
        elif fault == "wrong claim":
            stored[KEY]["input"] = "in-other"
        elif fault == "changed input":
            monkeypatch.setattr(scorer.modal, "current_input_id", lambda: "in-other")
        elif fault == "changed call":
            monkeypatch.setattr(
                scorer.modal, "current_function_call_id", lambda: "fc-other"
            )
        elif fault is not None:
            # Even two matching records must agree with this invocation.
            stored[KEY][fault] = "other"
            lock.write_bytes(encode(stored[KEY]))

    def read_claim(key: str) -> dict[str, str]:
        events.append("verify-lock")
        return stored[key]

    def before_forms(first: int, count: int) -> None:
        assert (first, count) == (24, 32)
        events.append("before_forms")
        raise StopIteration

    claims.put.side_effect = put
    claims.__getitem__.side_effect = read_claim
    vol.commit.side_effect = commit
    vol.reload.side_effect = reload
    guarded_forms = Mock(side_effect=before_forms)
    monkeypatch.setattr(panel, "forms", guarded_forms)
    if fault is None:
        with pytest.raises(StopIteration):
            scorer.score(BOUND, AUTH)
        assert events == [
            "reload",
            "claim",
            "commit-lock",
            "reload",
            "verify-lock",
            "before_forms",
        ]
        print(events)
    else:
        with pytest.raises((ValueError, FileNotFoundError, KeyError)):
            scorer.score(BOUND, AUTH)
        assert events[:4] == ["reload", "claim", "commit-lock", "reload"]
        guarded_forms.assert_not_called()


def test_report_replays_json_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = {
        rec: {
            name: {
                "families": [(1, 2, 3, 4, 2)] * 32,
                "ppl_ratio": 1.0,
                "bug_margin": 0.0,
            }
            for name in METHODS
        }
        for rec in ("2", "4")
    }
    blobs = scorer.report(rows, BOUND, AUTH, OWNER)
    for name, blob in blobs.items():
        (tmp_path / name).write_bytes(blob)
    assert json.loads(blobs["measurements.json"])["2"]["dynamic"]["families"][0] == [
        1,
        2,
        3,
        4,
        2,
    ]
    replay(tmp_path, AUTH, BOUND)
    claim = scorer.claim_record(BOUND, AUTH, OWNER, "fc-test")
    lock = tmp_path / "mock.lock"
    lock.write_bytes(encode(claim))
    monkeypatch.setattr(scorer, "VOL", Mock())
    monkeypatch.setattr(scorer, "LOCK", lock)
    monkeypatch.setattr(scorer, "OUTPUT", tmp_path)
    monkeypatch.setattr(scorer, "registry", lambda: {KEY: claim})
    monkeypatch.setattr(scorer, "verify", lambda: BOUND)
    assert scorer.export_reader(BOUND, AUTH) == blobs
    receipt = json.loads(blobs["receipt.json"])
    (tmp_path / "receipt.json").write_bytes(encode(receipt | {"input": "in-other"}))
    with pytest.raises(ValueError, match="receipt owner"):
        scorer.export_reader(BOUND, AUTH)
    (tmp_path / "summary.json").write_bytes(b"{}")
    receipt["summary"] = hashlib.sha256(b"{}").hexdigest()
    (tmp_path / "receipt.json").write_bytes(encode(receipt))
    with pytest.raises(ValueError, match="contrast replay"):
        scorer.export_reader(BOUND, AUTH)


def test_readout_partition_and_calibration() -> None:
    import torch
    from analysis import fit, ppl

    torch.manual_seed(5)
    x = torch.randn(10, 40, dtype=torch.float64)
    edit = torch.randn(2, 40, dtype=torch.float64) / 10
    labels = torch.tensor([4, 6])
    truth = torch.arange(10)
    before = torch.randn(10, 12, dtype=torch.float64)
    after = before.clone()
    after[:, labels] += x @ edit.T
    base = before.log_softmax(1)
    expected = (base.diag() - after.log_softmax(1).diag()).mean().exp()
    cal = {"prose": base[:, labels], "hidden": x, "labels": labels, "indices": truth}
    assert ppl(cal, edit) == pytest.approx(float(expected))
    records = [
        {
            "logp": torch.randn(
                512 if i in (8, 9, 10, 11) else 256, 2, dtype=torch.float64
            ),
            "rows": torch.randn(2, 40, dtype=torch.float64),
            "hidden": torch.randn(256, 40, dtype=torch.float64),
        }
        for i in range(14)
    ]
    edits = fit(records, 2, cal)
    assert set(edits) == METHODS
    assert all(0 < ppl(cal, e) <= 1.010 for e in edits.values())
    assert float(edits["unchanged"].abs().max()) == 0
