from pathlib import Path

import pytest
from contrasts import METHODS, summarize
from panel import forms
from score_frozen import human, task
from importlib import import_module

reserve = import_module("stage2_scorer.evaluate_heldout").reserve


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


def test_gate(tmp_path: Path) -> None:
    from unittest.mock import Mock

    for valid in ("in-x", "in-abc123:100-0"):
        task(valid)
    for invalid in ("in-x:1", "in-", "in-x:1-2x", "foo"):
        with pytest.raises(ValueError):
            task(invalid)
    with pytest.raises(ValueError):
        human("human:someone")
    claim = Mock()
    vol = Mock()
    record = {
        "input": "in-test:1-0",
        "authorization": "human:00000000-0000-4000-8000-000000000001",
    }
    lock = tmp_path / "mock"
    claim.put.return_value = False
    with pytest.raises(FileExistsError):
        reserve(claim, lock, record, vol)
    assert not lock.exists()
    claim.put.return_value = True
    reserve(claim, lock, record, vol)
    vol.commit.assert_called_once()
    with pytest.raises(FileExistsError):
        reserve(claim, lock, record, vol)
    assert claim.put.call_args.kwargs == {"skip_if_exists": True}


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
